"""Wang et al. 的 CNNDetection（ResNet-50／ProGAN）adapter。"""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from torch import Tensor, nn
from torchvision import transforms
from torchvision.models import resnet50

from models.base import ExplainableFaceDetector


_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _weights_id(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{path.name} sha256:{digest.hexdigest()}"


class CNNDetection(ExplainableFaceDetector):
    name = "cnndetection"
    threshold = 0.5
    threshold_source = (
        "CNNDetection demo_dir.py 的 0.5；等於門檻時依共用規格判為假圖（>=）"
    )
    preprocessing = (
        "共用 EXIF 校正與 RGB uint8；沿用官方 demo.py 預設，不 resize、不裁切；"
        f"ToTensor (0–1)，ImageNet Normalize mean={_MEAN}, std={_STD}"
    )

    def __init__(self, *, weights_path: Path, device: str) -> None:
        self.device = torch.device(device)
        # 官方模型是單輸出的 ResNet-50，完整權重由 checkpoint 提供。
        self.model = resnet50(weights=None, num_classes=1)
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, Mapping) or not isinstance(
                checkpoint.get("model"), Mapping
            ):
                raise ValueError(f"CNNDetection 權重缺少 model state dict：{weights_path}")
            self.model.load_state_dict(checkpoint["model"], strict=True)
        except (EOFError, RuntimeError, UnpicklingError) as error:
            raise ValueError(f"無法載入 CNNDetection 權重 {weights_path}：{error}") from error

        self.weights_id = _weights_id(weights_path)
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=_MEAN, std=_STD),
        ])

    def preprocess_tensor(self, image: np.ndarray) -> Tensor:
        return self.transform(image).unsqueeze(0).to(self.device)

    def forward_logits(self, tensor: Tensor) -> Tensor:
        return self.model(tensor).squeeze(1)

    def get_target_layers(self) -> Mapping[str, nn.Module]:
        return {"layer3": self.model.layer3, "layer4": self.model.layer4}
