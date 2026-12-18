"""Shared loaders, batched GPU inference, and metrics for shortcut & architecture study."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
WEIGHTS_DIR = REPO_ROOT / "weights"
OUT_DIR = REPO_ROOT / "results" / "shortcut_study"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPARISONS = [
    ("ffhq vs stylegan", ("ffhq", "stylegan")),
    ("wiki vs text2img", ("wiki", "text2img")),
    ("wiki vs inpainting", ("wiki", "inpainting")),
    ("all", None),
]


def load_test_manifest() -> list[dict[str, str]]:
    manifest_path = REPO_ROOT / "data" / "test_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2302:
        raise ValueError(f"Expected 2,302 audited test rows, got {len(rows)} from {manifest_path}")
    return rows


def load_all_images(rows: list[dict[str, str]]) -> np.ndarray:
    """Load all 2,302 test images (256x256x3 uint8) into RAM for fast experiments."""
    imgs = np.empty((len(rows), 256, 256, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        p = DATA_ROOT / r["path"]
        if not p.is_file():
            p = REPO_ROOT / r["path"]
        with Image.open(p) as im:
            imgs[i] = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return imgs


def load_models(device: str = "cuda") -> dict[str, object]:
    import clip
    from models.cnndetection import CNNDetection
    from models.syntheticsight import SyntheticSightDetector
    from models.univfd import UnivFDDetector

    clip_cache = WEIGHTS_DIR / "clip"
    orig_clip_load = clip.load
    if clip_cache.is_dir():
        def _local_clip_load(name, device="cpu", jit=False, download_root=None):
            return orig_clip_load(name, device=device, jit=jit, download_root=str(clip_cache))
        clip.load = _local_clip_load
    try:
        univfd = UnivFDDetector(weights_path=WEIGHTS_DIR / "univfd_fc_weights.pth", device=device)
    finally:
        clip.load = orig_clip_load

    cnn = CNNDetection(weights_path=WEIGHTS_DIR / "blur_jpg_prob0.5.pth", device=device)
    synth = SyntheticSightDetector(weights_path=WEIGHTS_DIR / "syntheticsight.pth", device=device)
    return {
        "cnndetection": cnn,
        "syntheticsight": synth,
        "univfd": univfd,
    }


@torch.inference_mode()
def score_images(
    model_name: str,
    detector: object,
    images: np.ndarray,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast batched GPU inference returning (logits, probs) matching official preprocessing."""
    n = len(images)
    logits_out = np.empty(n, dtype=np.float32)
    device = detector.device

    if model_name == "cnndetection":
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        for start in range(0, n, batch_size):
            batch_np = images[start : start + batch_size]
            x = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            logits_out[start : start + len(batch_np)] = detector.forward_logits(x).cpu().numpy()

    elif model_name == "syntheticsight":
        tf = detector.transform
        for start in range(0, n, batch_size):
            batch_np = images[start : start + batch_size]
            x = torch.stack([tf(Image.fromarray(im)) for im in batch_np]).to(device)
            logits_out[start : start + len(batch_np)] = detector.forward_logits(x).cpu().numpy()

    elif model_name == "univfd":
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        bs = min(batch_size, 64)
        for start in range(0, n, bs):
            batch_np = images[start : start + bs]
            # Official CenterCrop(224) on 256x256 -> slice [16:240, 16:240]
            cropped = batch_np[:, 16:240, 16:240, :]
            x = torch.from_numpy(cropped).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            logits_out[start : start + len(batch_np)] = detector.forward_logits(x).cpu().numpy()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    probs_out = 1.0 / (1.0 + np.exp(-np.clip(logits_out, -60.0, 60.0)))
    return logits_out, probs_out


def compute_group_aucs(
    rows: list[dict[str, str]],
    scores: np.ndarray,
) -> dict[str, float]:
    y = np.array([int(r["label"]) for r in rows])
    subs = np.array([r["subset"] for r in rows])
    out: dict[str, float] = {}
    for comp_name, allowed in COMPARISONS:
        if allowed is None:
            mask = np.ones(len(rows), dtype=bool)
        else:
            mask = np.isin(subs, allowed)
        out[comp_name] = float(roc_auc_score(y[mask], scores[mask]))
    return out


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
