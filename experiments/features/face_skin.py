"""Local MediaPipe segmentation of visible facial skin."""

import hashlib
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image


MODEL_PATH = Path(__file__).resolve().parents[2] / "weights" / "selfie_multiclass_256x256.tflite"
MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
FACE_SKIN_CATEGORY = 3


class FaceSkinSegmenter:
    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"找不到皮膚分割模型 {MODEL_PATH}，下載方式見 docs/ROI_PHASE2.md")
        if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError(f"皮膚分割模型 SHA-256 不符：{MODEL_PATH}")
        self.model = Interpreter(model_path=str(MODEL_PATH), num_threads=2)
        self.model.allocate_tensors()
        input_details = self.model.get_input_details()[0]
        self.input_index = input_details["index"]
        self.output_index = self.model.get_output_details()[0]["index"]
        _, height, width, _ = input_details["shape"]
        self.input_size = (int(width), int(height))

    def visible_skin(self, rgb: np.ndarray) -> np.ndarray:
        image = Image.fromarray(rgb)
        resized = image.resize(self.input_size, Image.Resampling.BILINEAR)
        # The model metadata specifies a mean and standard deviation of 127.5.
        normalized = (np.asarray(resized, dtype=np.float32) - 127.5) / 127.5
        self.model.set_tensor(self.input_index, normalized[None])
        self.model.invoke()
        categories = self.model.get_tensor(self.output_index)[0].argmax(axis=-1)
        skin = Image.fromarray(categories == FACE_SKIN_CATEGORY)
        return np.asarray(skin.resize(image.size, Image.Resampling.NEAREST), dtype=bool)
