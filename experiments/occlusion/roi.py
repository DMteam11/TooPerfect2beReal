"""HSIANG 的共用 ROI／Mask 工具（roi_v1）。

規格見 INTERFACE_CONTRACT.md 第 5 節：輸入為 load_rgb_image 讀出的 RGB 影像，
座標為同一影像的 H×W，原點左上，索引 [y, x]；ROI 在各模型裁切或縮放之前產生。
區域點位與失敗條件見同目錄的 roi_v1.json。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("roi_v1.json")
REGION_NAMES = ("eyes", "mouth", "cheeks", "skin", "background")

_landmarker = None


@dataclass
class ROIResult:
    sample_id: str
    roi_failed: int
    failure_reason: str | None
    n_faces: int
    face_side_px: float | None
    masks: dict = field(default_factory=dict)      # 區域名稱 -> bool (H, W)；失敗時為空
    controls: dict = field(default_factory=dict)   # 同面積隨機對照；失敗時為空
    control_failures: list = field(default_factory=list)  # [(區域名稱, 原因)]


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _get_landmarker(cfg: dict):
    # 模型只載入一次；設定以第一次載入的為準。
    global _landmarker
    if _landmarker is None:
        import face_alignment

        lcfg = cfg["landmarks"]
        _landmarker = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            device=lcfg["device"],
            flip_input=lcfg["flip_input"],
            face_detector=lcfg["face_detector"],
            compile=lcfg["compile"],
        )
    return _landmarker


def detect_face(rgb: np.ndarray, cfg: dict):
    """回傳 (landmarks 或 None, 臉數, 臉邊長 或 None, 失敗原因 或 None)。

    與 YUZI 的 Landmarker 相同：大圖先縮到最長邊 detect_max_side 再偵測，結果對回原尺寸；只取最大的臉。
    """
    h, w = rgb.shape[:2]
    max_side = cfg["landmarks"]["detect_max_side"]
    scale = min(1.0, max_side / max(h, w))
    det = rgb
    sx = sy = 1.0
    if scale < 1.0:
        dw, dh = round(w * scale), round(h * scale)
        det = np.asarray(Image.fromarray(rgb).resize((dw, dh), Image.BILINEAR))
        sx, sy = dw / w, dh / h

    res = _get_landmarker(cfg).get_landmarks_from_image(det, return_bboxes=True)
    lms, _, boxes = res if isinstance(res, tuple) else (res, None, None)
    if not lms:
        return None, 0, None, "no_face"

    n = len(lms)
    i = 0
    if boxes is not None and len(boxes) == n:
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        i = int(np.argmax(areas))

    lm = np.asarray(lms[i], dtype=np.float64)[:, :2] / np.array([sx, sy])
    if lm.shape != (cfg["landmarks"]["points"], 2):
        return None, n, None, "not_68_points"
    if (lm < 0).any() or (lm[:, 0] >= w).any() or (lm[:, 1] >= h).any():
        return None, n, None, "out_of_bounds"

    side = float(max(np.ptp(lm[:, 0]), np.ptp(lm[:, 1])))
    if side < cfg["min_face_side_px"]:
        return None, n, side, "face_too_small"
    return lm, n, side, None


def _poly_mask(points: np.ndarray, h: int, w: int) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([(float(x), float(y)) for x, y in points], fill=255)
    return np.asarray(img) > 0


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * px + 1))
    return np.asarray(img) > 0


def _hull_mask(lm: np.ndarray, idx, h: int, w: int) -> np.ndarray:
    pts = lm[list(idx)]
    hull = ConvexHull(pts)
    return _poly_mask(pts[hull.vertices], h, w)


def build_masks(lm: np.ndarray, cfg: dict, h: int, w: int) -> dict:
    """依 roi_v1.json 產生五個區域的布林遮罩（H×W）。"""
    dil = cfg["dilate_px"]
    regions = cfg["regions"]

    eyes = np.zeros((h, w), dtype=bool)
    for poly in regions["eyes"]["polygons"]:
        eyes |= _dilate(_poly_mask(lm[poly], h, w), dil)

    mouth = _dilate(_poly_mask(lm[regions["mouth"]["polygons"][0]], h, w), dil)
    nose = _dilate(_hull_mask(lm, cfg["nose"]["points"], h, w), dil)
    brows = _dilate(_hull_mask(lm, cfg["brows"]["points"], h, w), dil)
    face = _hull_mask(lm, regions["skin"]["hull_points"], h, w)

    skin = face & ~(eyes | mouth | nose | brows)

    cheeks = np.zeros((h, w), dtype=bool)
    for poly in regions["cheeks"]["polygons"]:
        cheeks |= _poly_mask(lm[poly], h, w)
    cheeks = cheeks & ~(eyes | mouth) & skin

    background = ~(face | eyes | mouth)

    return {"eyes": eyes, "mouth": mouth, "cheeks": cheeks, "skin": skin, "background": background}


def build_controls(masks: dict, sample_id: str, cfg: dict):
    """同面積隨機對照：每個區域平移到影像內、且不與原區域重疊，面積不變。"""
    h, w = next(iter(masks.values())).shape
    ctl = cfg["control"]
    controls, failures = {}, []
    for name, m in masks.items():
        if name in ctl["exclude_regions"]:
            failures.append((name, "excluded"))
            continue
        if not m.any():
            failures.append((name, "empty_region"))
            continue

        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if (h - 1 - y1) < -y0 or (w - 1 - x1) < -x0:
            failures.append((name, "no_room_to_shift"))
            continue

        seed = int(hashlib.sha256(f"{sample_id}|{name}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        found = False
        for _ in range(ctl["max_tries"]):
            dy = int(rng.integers(-y0, h - y1))
            dx = int(rng.integers(-x0, w - x1))
            shifted = np.roll(m, (dy, dx), axis=(0, 1))
            if not (shifted & m).any():
                controls[name] = shifted
                found = True
                break
        if not found:
            failures.append((name, "no_valid_shift"))
    return controls, failures


def compute_roi(rgb: np.ndarray, sample_id: str, cfg: dict | None = None) -> ROIResult:
    """對一張 RGB uint8 影像（H×W×3）計算 roi_v1。定位失敗時 roi_failed=1，遮罩集合為空。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"需要 H×W×3 的 RGB 影像，收到 {rgb.shape}")
    cfg = cfg or load_config()
    h, w = rgb.shape[:2]

    lm, n_faces, side, reason = detect_face(rgb, cfg)
    if reason is not None:
        return ROIResult(sample_id, 1, reason, n_faces, side)

    masks = build_masks(lm, cfg, h, w)
    controls, failures = build_controls(masks, sample_id, cfg)
    return ROIResult(sample_id, 0, None, n_faces, side, masks, controls, failures)


# ----------------------------------------------------------------- 命令列入口（pilot 執行與紀錄）

def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> None:
    from data.manifest import load_manifest, load_rgb_image

    ap = argparse.ArgumentParser(description="執行 roi_v1 並寫出執行紀錄")
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--manifest", required=True, help="相對於專案根目錄")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True, help="輸出資料夾，會寫入 roi_run.json")
    ap.add_argument("--save-png", default=None, help="可選：遮罩 PNG 輸出資料夾，僅供目視檢查")
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    manifest_path = (PROJECT_DIR / args.manifest).resolve()
    samples = load_manifest(manifest_path, args.split)
    out_dir = (PROJECT_DIR / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import face_alignment
    import torch

    started = time.time()
    failed, control_failed, control_excluded, digests = [], {}, {}, []
    ok = 0
    for s in samples:
        digests.append((s.sample_id, _sha256_file(s.path)))
        rgb = load_rgb_image(s.path)
        res = compute_roi(rgb, s.sample_id, cfg)
        if res.roi_failed:
            failed.append({"sample_id": s.sample_id, "reason": res.failure_reason, "n_faces": res.n_faces})
            continue
        ok += 1
        for name, reason in res.control_failures:
            bucket = control_excluded if reason == "excluded" else control_failed
            bucket[name] = bucket.get(name, 0) + 1
        if args.save_png:
            from PIL import Image as _Image

            png_dir = (PROJECT_DIR / args.save_png).resolve() / s.sample_id
            png_dir.mkdir(parents=True, exist_ok=True)
            for name, m in res.masks.items():
                _Image.fromarray((m * 255).astype(np.uint8)).save(png_dir / f"{name}.png")

    reasons: dict[str, int] = {}
    for f in failed:
        reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1

    run = {
        "roi_version": cfg["version"],
        "config_sha256": _sha256_file(Path(args.config)),
        "commit": _git_commit(),
        "manifest": manifest_path.name,
        "manifest_sha256": _sha256_file(manifest_path),
        "split": args.split,
        "sample_count": len(samples),
        "image_digest_sha256": hashlib.sha256(
            "".join(f"{sid}:{h}\n" for sid, h in sorted(digests)).encode("utf-8")
        ).hexdigest(),
        "seed_rule": cfg["control"]["seed_rule"],
        "device": cfg["landmarks"]["device"],
        "face_alignment_version": getattr(face_alignment, "__version__", None),
        "torch_version": torch.__version__,
        "ok": ok,
        "roi_failed": len(failed),
        "failure_reasons": reasons,
        "failed_samples": failed,
        "control_excluded_by_region": control_excluded,
        "control_failures_by_region": control_failed,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "roi_run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"roi_v1：{ok} 成功，{len(failed)} 失敗；紀錄寫入 {out_dir / 'roi_run.json'}")


if __name__ == "__main__":
    main()
