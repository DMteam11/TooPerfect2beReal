"""目視檢查用：把 pilot 的幾張代表圖的遮罩與平滑結果並排存成 PNG。

用 experiments/occlusion/run.py 的 build_sources，與正式程式使用同一套遮罩與平滑。
用法：python -m tools.visualize_occlusion --merged results/pilot_occlusion_merged_v2/perturbations.csv --out results/review_occlusion
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi
from experiments.occlusion import run as occ
from experiments.occlusion.perturb import smooth_edit
from experiments.occlusion.roi import load_config

TILE = 256
PILOT = Path("data/pilot_manifest.csv")


def pick_samples(rows: list[dict]) -> dict[str, str]:
    """為四種情況各挑一張圖（以 cnndetection、official 門檻為準）。"""
    rows = [r for r in rows if r["model"] == "cnndetection" and r["threshold_id"] == "official"]
    by_sample: dict[str, list[dict]] = {}
    for r in rows:
        by_sample.setdefault(r["sample_id"], []).append(r)

    def ok(sid: str, pid: str) -> bool:
        return any(r["perturbation_id"] == pid and r["score_modified"] != "" for r in by_sample[sid])

    picks: dict[str, str] = {}
    for sid, rs in by_sample.items():
        if rs[0]["roi_failed"] == "1":
            picks.setdefault("roi_failed", sid)
        elif not ok(sid, "forehead|real|occlude|127"):
            picks.setdefault("forehead_insufficient", sid)
        elif not ok(sid, "skin|real|frequency|strong"):
            picks.setdefault("skin_smoothing_skipped", sid)
        elif ok(sid, "skin|real|frequency|strong"):
            picks.setdefault("normal", sid)
        if len(picks) == 4:
            break
    return picks


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32)
    red = np.array([255, 0, 0], dtype=np.float32)
    out[mask] = out[mask] * 0.5 + red * 0.5
    return np.clip(out, 0, 255).astype(np.uint8)


def tile(img: np.ndarray, label: str) -> Image.Image:
    canvas = Image.new("RGB", (TILE, TILE + 18), (255, 255, 255))
    canvas.paste(Image.fromarray(img).resize((TILE, TILE)), (0, 18))
    ImageDraw.Draw(canvas).text((4, 3), label, fill=(0, 0, 0))
    return canvas


def render(sample_id: str, path: Path, roi_cfg: dict, perturb_cfg: dict, segmenter, out: Path, tag: str) -> None:
    rgb = load_rgb_image(path)
    roi = compute_skin_roi(rgb, sample_id, roi_cfg)
    top = [tile(rgb, f"original {sample_id}")]
    if roi.roi_failed:
        top.append(tile(rgb, f"ROI failed: {roi.failure_reason}"))
        bottom: list[Image.Image] = []
    else:
        visible = segmenter.visible_skin(rgb)
        sources = occ.build_sources(rgb, roi, visible, roi_cfg, perturb_cfg, sample_id)
        for name in ("eyes", "mouth", "cheeks", "forehead", "skin", "background", "left_half", "right_half"):
            pid = f"{name}|real|occlude|127"
            if pid in sources:
                top.append(tile(overlay(rgb, sources[pid]), f"mask {name}"))
            else:
                top.append(tile(rgb, f"{name}: none (insufficient)"))
        bottom = []
        diff_tiles = []
        for pid, label in (
            ("skin|real|frequency|strong", "skin frequency"),
            ("skin|real|bilateral|strong", "skin bilateral"),
            ("background|ctl|frequency|strong", "background control frequency"),
            ("background|ctl|bilateral|strong", "background control bilateral"),
            ("eyes|ctl|occlude|127", "eyes control (random position)"),
        ):
            if pid not in sources:
                bottom.append(tile(rgb, f"{label}: skipped"))
                continue
            method = pid.split("|")[2]
            if method == "occlude":
                result = occ._modified(rgb, occ.Planned(pid, "eyes", "ctl", "occlude", "127", {"fill": 127}), sources[pid])
            else:
                result = smooth_edit(rgb, sources[pid], method, amount=1.0)
            bottom.append(tile(result, label))
            diff = np.abs(result.astype(np.float32) - rgb.astype(np.float32)).mean(axis=2)
            amplified = np.clip(diff * 8, 0, 255).astype(np.uint8)
            diff_tiles.append(tile(np.stack([amplified] * 3, axis=2), label + " (diff x8)"))

    width = TILE * max(len(top), len(bottom) or 1)
    height = (TILE + 18) * (2 if bottom else 1)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    for i, t in enumerate(top):
        sheet.paste(t, (i * TILE, 0))
    for i, t in enumerate(bottom):
        sheet.paste(t, (i * TILE, TILE + 18))
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{tag}_{sample_id}.png"
    sheet.save(target)
    print(target)
    if not roi.roi_failed and diff_tiles:
        dsheet = Image.new("RGB", (TILE * len(diff_tiles), TILE + 18), (255, 255, 255))
        for i, t in enumerate(diff_tiles):
            dsheet.paste(t, (i * TILE, 0))
        dtarget = out / f"{tag}_{sample_id}_diff.png"
        dsheet.save(dtarget)
        print(dtarget)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="產生遮擋與平滑的目視對照圖")
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    with args.merged.open(encoding="utf-8") as s:
        picks = pick_samples(list(csv.DictReader(s)))
    manifest = {s.sample_id: s for s in load_manifest(PILOT, "pilot", require_generator=True)}
    roi_cfg = load_config()
    perturb_cfg = occ.load_perturb_config()
    segmenter = FaceSkinSegmenter()
    for tag, sid in picks.items():
        render(sid, manifest[sid].path, roi_cfg, perturb_cfg, segmenter, args.out, tag)


if __name__ == "__main__":
    main()
