"""Visualize CNNDetection fake-logit sensitivity from pilot faces and random noise."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import expit
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter, MODEL_PATH
from experiments.features.skin import compute_skin_roi, measure_skin
from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_test import CAV_DIR, WEIGHTS
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection

OUT = Path("results/score_direction")
FACE_COUNT = 2
SEED = 20261206
RMS_BUDGET = 8 / 255
FACE_STEPS = 24
NOISE_STEPS = 100
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
STD = torch.tensor([.229, .224, .225])[None, :, None, None]


def save_image(path, tensor):
    array = (tensor.detach().clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(path)
    return array


def tensor_from_array(array):
    return torch.from_numpy(array.copy()).permute(2, 0, 1)[None].float() / 255


def score(model, image):
    return model.forward_logits((image - MEAN) / STD)


def normalize(vector, radius):
    norm = torch.linalg.vector_norm(vector)
    if norm == 0 or not torch.isfinite(norm):
        raise ValueError("Invalid perturbation norm")
    return vector * (radius / norm)


def project(image, original, radius):
    delta = image - original
    norm = torch.linalg.vector_norm(delta)
    if norm > radius:
        delta = delta * (radius / norm)
    return (original + delta).clamp(0, 1)


def multi_step(model, original, radius, sign):
    current = original.clone()
    for _ in range(FACE_STEPS):
        current = current.detach().requires_grad_(True)
        grad = torch.autograd.grad(score(model, current).sum(), current)[0]
        with torch.no_grad():
            current = project(current + sign * normalize(grad, radius / 6), original, radius)
    return current.detach()


def attribution_regions(rgb, sample_id, segmenter, config):
    roi = compute_skin_roi(rgb, sample_id, config)
    if roi.roi_failed:
        return None, roi.failure_reason
    visible = segmenter.visible_skin(rgb)
    metrics, forehead = measure_skin(rgb, roi, visible)
    skin = (roi.masks["cheeks"] & visible) | forehead
    if metrics["forehead_laplacian_variance"] is None:
        return None, "insufficient_forehead"
    face = ~roi.masks["background"] | forehead
    return {"skin": skin, "other_face": face & ~skin, "background": ~face}, ""


def make_panel(path, tiles):
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    width, height = tiles[0][1].size
    panel = Image.new("RGB", (width * len(tiles), height + 31), "white")
    draw = ImageDraw.Draw(panel)
    for i, (label, image) in enumerate(tiles):
        draw.text((i * width + 4, 6), label, fill="black", font=font)
        panel.paste(image, (i * width, 31))
    panel.save(path)


def face_experiment(model):
    samples = {s.sample_id: s for s in load_manifest(Path("data/pilot_manifest.csv"), "pilot")}
    rows = [r for r in read_rows(CAV_DIR / "split.csv")
            if r["eligible"] == "True" and r["split"] == "heldout"]
    selected = [r for subset in ("ffhq", "wiki", "stylegan", "text2img", "inpainting")
                for r in [x for x in rows if x["subset"] == subset][:FACE_COUNT]]
    if len(selected) != FACE_COUNT * 5:
        raise ValueError("Insufficient held-out pilot samples")
    torch.manual_seed(SEED)
    segmenter = FaceSkinSegmenter()
    config = load_config(CONFIG_PATH)
    results, masks_log = [], []
    for row in selected:
        sample = samples[row["sample_id"]]
        rgb = load_rgb_image(sample.path)
        original = tensor_from_array(rgb)
        radius = RMS_BUDGET * original.numel() ** .5
        variable = original.clone().requires_grad_(True)
        initial = score(model, variable)
        gradient = torch.autograd.grad(initial.sum(), variable)[0]
        with torch.no_grad():
            single = normalize(gradient, radius)
            random = normalize(torch.randn_like(original), radius)
            variants = {
                "one_increase": project(original + single, original, radius),
                "one_decrease": project(original - single, original, radius),
                "random": project(original + random, original, radius),
            }
        variants["iter_increase"] = multi_step(model, original, radius, 1)
        variants["iter_decrease"] = multi_step(model, original, radius, -1)
        regions, failure = attribution_regions(rgb, sample.sample_id, segmenter, config)
        masks_log.append({"sample_id": sample.sample_id, "roi_failure": failure})
        tiles = [("original", Image.fromarray(rgb))]
        for name in ("one_increase", "one_decrease", "iter_increase", "iter_decrease", "random"):
            output_file = OUT / f"{sample.sample_id}_{name}.png"
            image = save_image(output_file, variants[name])
            actual = tensor_from_array(image)
            change = image.astype(np.int16) - rgb.astype(np.int16)
            energy = np.sum(change.astype(float) ** 2, axis=2)
            total = energy.sum()
            with torch.no_grad():
                logit = float(score(model, actual).item())
            record = {
                "sample_id": sample.sample_id, "subset": row["subset"], "label": sample.label,
                "variant": name, "original_logit": float(initial.item()), "logit": logit,
                "delta_logit": logit - float(initial.item()),
                "probability": float(expit(logit)), "original_probability": float(expit(initial.item())),
                "delta_rgb_rms": float(np.sqrt(np.mean(change.astype(float) ** 2)) / 255),
                "delta_rgb_max": float(np.max(abs(change)) / 255),
                "skin_energy_fraction": "", "other_face_energy_fraction": "", "background_energy_fraction": "",
                "roi_failure": failure,
            }
            if regions is not None and total > 0:
                for region, mask in regions.items():
                    record[f"{region}_energy_fraction"] = float(energy[mask].sum() / total)
            results.append(record)
            tiles.append((name.replace("_", " "), Image.fromarray(image)))
        make_panel(OUT / f"{sample.sample_id}_comparison.png", tiles)
        # Shared fixed 8x scaling allows visual comparisons across images.
        delta_tiles = [("original", Image.fromarray(rgb))]
        for name in ("one_increase", "one_decrease", "iter_increase", "iter_decrease", "random"):
            image = np.asarray(Image.open(OUT / f"{sample.sample_id}_{name}.png")).astype(float)
            signed = (image - rgb.astype(float)) * 8 + 128
            delta_tiles.append((f"{name} diff x8", Image.fromarray(np.clip(signed, 0, 255).astype(np.uint8))))
        make_panel(OUT / f"{sample.sample_id}_differences.png", delta_tiles)
        print(f"Face {sample.sample_id} ({row['subset']}) complete", flush=True)
    return results, selected, masks_log


def noise_experiment(model):
    results = []
    for seed in (42, 123, 2026):
        generator = torch.Generator().manual_seed(seed)
        initial = (.5 + .1 * torch.randn((1, 3, 256, 256), generator=generator)).clamp(0, 1)
        initial_array = save_image(OUT / f"noise_{seed}_initial.png", initial)
        initial = tensor_from_array(initial_array)
        with torch.no_grad():
            initial_logit = float(score(model, initial).item())
        row_tiles = [("initial noise", Image.fromarray(initial_array))]
        for name, sign in (("increase", 1), ("decrease", -1)):
            pixels = initial.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([pixels], lr=.02)
            for _ in range(NOISE_STEPS):
                optimizer.zero_grad()
                logits = score(model, pixels)
                tv = (pixels[:, :, :, 1:] - pixels[:, :, :, :-1]).square().mean()
                tv += (pixels[:, :, 1:, :] - pixels[:, :, :-1, :]).square().mean()
                loss = -sign * logits.mean() + .1 * (pixels - .5).square().mean() + .5 * tv
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    pixels.clamp_(0, 1)
            arr = save_image(OUT / f"noise_{seed}_{name}.png", pixels)
            with torch.no_grad():
                final = float(score(model, tensor_from_array(arr)).item())
            results.append({"seed": seed, "variant": name, "initial_logit": initial_logit,
                            "final_logit": final, "delta_logit": final - initial_logit,
                            "initial_probability": float(expit(initial_logit)),
                            "final_probability": float(expit(final))})
            row_tiles.append((f"fake logit {name}", Image.fromarray(arr)))
        make_panel(OUT / f"noise_{seed}_comparison.png", row_tiles)
        print(f"Noise seed {seed} complete", flush=True)
    return results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    model.model.requires_grad_(False)
    faces, selected, masks_log = face_experiment(model)
    noise = noise_experiment(model)
    write_csv(OUT / "faces.csv", faces)
    write_csv(OUT / "noise.csv", noise)
    info = {
        "model_sha256": digest(WEIGHTS), "pilot_manifest_sha256": digest(Path("data/pilot_manifest.csv")),
        "split_sha256": digest(CAV_DIR / "split.csv"), "roi_config_sha256": digest(CONFIG_PATH),
        "skin_model_sha256": digest(MODEL_PATH), "script_sha256": digest(Path(__file__)),
        "selected": [{"sample_id": r["sample_id"], "subset": r["subset"]} for r in selected],
        "mask_failures": [row for row in masks_log if row["roi_failure"]],
        "selection": "first two eligible held-out pilot images per subset",
        "face": {"rms_l2_budget": RMS_BUDGET, "one_step": "unit L2 input gradient",
                 "iterative_steps": FACE_STEPS, "iterative_step_l2": "radius / 6",
                 "random_seed": SEED, "random_control": "Gaussian L2-normalized direction",
                 "clipping": "[0,1] after L2 projection", "difference_display": "128 + 8 * signed RGB change, clipped"},
        "noise": {"seeds": [42, 123, 2026], "initialization": "Gaussian mean .5 std .1, clipped and quantized",
                  "steps": NOISE_STEPS, "optimizer": "Adam", "lr": .02,
                  "objective": "signed fake logit minus .1 image L2 around .5 minus .5 squared total variation",
                  "clipping": "[0,1] after each step"},
        "metrics": "all scores from original or quantized saved PNG images",
        "torch": str(torch.__version__),
    }
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
