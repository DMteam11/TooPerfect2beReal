"""目視檢查：把一張圖的所有遮罩、隨機位置、填法與平滑結果排成一張 PNG。

遮罩與改圖都呼叫 experiments/occlusion 的正式程式，看到的就是實驗實際使用的輸入。

用法（專案根目錄）：
    python -m tools.visualize_occlusion --manifest data/pilot_manifest.csv --split pilot --count 4 \
        --out results/review_occlusion
    可用 --samples 指定 sample_id。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi
from experiments.occlusion.perturb import OCCLUDE, occlude, smooth_edit
from experiments.occlusion.roi import load_config
from experiments.occlusion.run import Planned, build_sources, load_perturb_config, occlusion_plan, smoothing_plan

TILE, LABEL = 200, 18


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    out[mask] = (rgb[mask] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
    return out


def tile(image: np.ndarray, label: str) -> Image.Image:
    canvas = Image.new("RGB", (TILE, TILE + LABEL), "white")
    canvas.paste(Image.fromarray(image).resize((TILE, TILE)), (0, LABEL))
    ImageDraw.Draw(canvas).text((4, 3), label, fill="black")
    return canvas


def sheet(rows: list[list[Image.Image]]) -> Image.Image:
    canvas = Image.new("RGB", (TILE * max(map(len, rows)), (TILE + LABEL) * len(rows)), "white")
    for y, row in enumerate(rows):
        for x, image in enumerate(row):
            canvas.paste(image, (x * TILE, y * (TILE + LABEL)))
    return canvas


def render(rgb: np.ndarray, sample_id: str, segmenter: FaceSkinSegmenter, roi_cfg: dict, cfg: dict) -> Image.Image:
    """每個區域一列：各位置的遮罩，接著是該部位的四種填法；最後兩列是平滑與放大 8 倍的差異。"""
    roi = compute_skin_roi(rgb, sample_id, roi_cfg)
    first = [tile(rgb, f"original {sample_id}")]
    if roi.roi_failed:
        return sheet([first + [tile(rgb, f"ROI failed: {roi.failure_reason}")]])
    smoothing = smoothing_plan(cfg, [cfg["smooth"]["strength"]])
    sources = build_sources(rgb, roi, segmenter.visible_skin(rgb), sample_id, occlusion_plan(cfg) + smoothing,
                            roi_cfg, cfg)

    def cell(planned: Planned, draw, label: str) -> Image.Image:
        source = sources.get(planned)
        return tile(rgb, f"{label}: none") if source is None else tile(draw(source), label)

    fills = cfg["occlude"]["fills"]
    rows = [first]
    for region, kinds in cfg["occlude"]["region_kinds"].items():
        row = [cell(Planned(region, kind, OCCLUDE, fills[0]), lambda m: overlay(rgb, m), f"{region} {kind}")
               for kind in kinds]
        row += [cell(Planned(region, "real", OCCLUDE, fill), lambda m, fill=fill: occlude(rgb, m, fill),
                     f"{region} {fill}") for fill in fills]
        rows.append(row)
    edited = {p: smooth_edit(rgb, sources[p], p.method, p.strength) for p in smoothing if p in sources}
    if edited:
        rows.append([tile(image, f"{p.region} {p.method}") for p, image in edited.items()])
        rows.append([tile(np.clip(np.abs(image.astype(int) - rgb) * 8, 0, 255).astype(np.uint8), "difference x8")
                     for image in edited.values()])
    return sheet(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="產生遮擋與平滑的目視對照圖")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--samples", nargs="+", help="指定 sample_id；不指定時在 manifest 中等距取圖")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    samples = load_manifest(args.manifest, args.split, require_generator=True)
    if args.samples:
        samples = [s for s in samples if s.sample_id in set(args.samples)]
    else:
        samples = samples[::max(1, len(samples) // args.count)][:args.count]
    roi_cfg, cfg, segmenter = load_config(), load_perturb_config(), FaceSkinSegmenter()
    args.out.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        target = args.out / f"{sample.sample_id}.png"
        render(load_rgb_image(sample.path), sample.sample_id, segmenter, roi_cfg, cfg).save(target)
        print(target)


if __name__ == "__main__":
    main()
