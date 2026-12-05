"""Optimize pixels from random noise to visualize frozen layer2 CAV directions."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from experiments.features.tcav_activations import digest
from experiments.features.tcav_test import CAV_DIR, WEIGHTS
from models.cnndetection import CNNDetection

OUT = Path("results/tcav_activation_noise")
SEEDS = (42, 123, 2026)
STEPS = 160
LEARNING_RATE = .03


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    model.model.requires_grad_(False)
    index = json.loads((CAV_DIR / "cav_index.json").read_text())
    entries = {entry["name"]: entry for entry in index["cavs"]}
    vectors = {}
    for method in ("frequency", "bilateral"):
        name = f"layer2/mixed/{method}"
        path = CAV_DIR / f"layer2_mixed_{method}_cav.npz"
        if digest(path) != entries[name]["cav_sha256"]:
            raise ValueError(f"Frozen CAV mismatch: {name}")
        with np.load(path, allow_pickle=False) as archive:
            vectors[method] = torch.tensor(archive["cav"], dtype=torch.float32)
    rng = np.random.default_rng(20261205)
    random = rng.standard_normal(512)
    vectors["random"] = torch.tensor(random / np.linalg.norm(random), dtype=torch.float32)

    captured = {}

    def capture(_module, _inputs, output):
        captured["activation"] = output.mean(dim=(-2, -1))

    hook = model.model.layer2.register_forward_hook(capture)
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    results = []
    snapshots = {}
    try:
        initial_images = []
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            image = torch.clamp(.5 + .1 * torch.randn((3, 256, 256), generator=generator), 0, 1)
            initial_images.append(image)
            Image.fromarray((image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(
                OUT / f"seed_{seed}_initial.png"
            )
        initial = torch.stack(initial_images)
        for name, vector, sign in (
            ("frequency_plus", vectors["frequency"], 1),
            ("frequency_minus", vectors["frequency"], -1),
            ("bilateral_plus", vectors["bilateral"], 1),
            ("random_plus", vectors["random"], 1),
        ):
            pixels = initial.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([pixels], lr=LEARNING_RATE)

            def measure(images):
                logits = model.forward_logits((images - mean) / std)
                projection = captured["activation"] @ vector
                return logits, projection

            with torch.no_grad():
                initial_logit, initial_projection = measure(initial)
                initial_logit = initial_logit.clone()
                initial_projection = initial_projection.clone()
            for step in range(STEPS):
                optimizer.zero_grad()
                _, projection = measure(pixels)
                tv = (pixels[:, :, :, 1:] - pixels[:, :, :, :-1]).square().mean()
                tv += (pixels[:, :, 1:, :] - pixels[:, :, :-1, :]).square().mean()
                loss = -sign * projection.mean() + .1 * (pixels - .5).square().mean() + .5 * tv
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    pixels.clamp_(0, 1)
            with torch.no_grad():
                arrays = (pixels.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
                quantized = torch.from_numpy(arrays.copy()).permute(0, 3, 1, 2).float() / 255
                final_logit, final_projection = measure(quantized)
                for i, seed in enumerate(SEEDS):
                    Image.fromarray(arrays[i]).save(OUT / f"seed_{seed}_{name}.png")
                    snapshots[seed, name] = arrays[i]
                    results.append({
                        "seed": seed, "direction": name,
                        "initial_projection": float(initial_projection[i]),
                        "final_projection": float(final_projection[i]),
                        "projection_change": float(final_projection[i] - initial_projection[i]),
                        "initial_fake_logit": float(initial_logit[i]),
                        "final_fake_logit": float(final_logit[i]),
                    })
            print(f"Completed {name} for {len(SEEDS)} seeds", flush=True)
    finally:
        hook.remove()

    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    for seed in SEEDS:
        panel = Image.new("RGB", (256 * 5, 286), "white")
        draw = ImageDraw.Draw(panel)
        tiles = [("initial noise", np.asarray(Image.open(OUT / f"seed_{seed}_initial.png")))]
        tiles.extend((name.replace("_", " "), snapshots[seed, name]) for name in
                     ("frequency_plus", "frequency_minus", "bilateral_plus", "random_plus"))
        for i, (label, pixels) in enumerate(tiles):
            draw.text((i * 256 + 5, 6), label, font=font, fill="black")
            panel.paste(Image.fromarray(pixels), (i * 256, 30))
        panel.save(OUT / f"seed_{seed}_comparison.png")

    with (OUT / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    info = {
        "seeds": SEEDS, "initialization": "independent RGB Gaussian noise, mean 0.5, std 0.1, clipped to [0,1]",
        "steps": STEPS, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "objective": "signed CAV projection minus 0.1 mean squared distance to 0.5 minus 0.5 squared total variation",
        "constraints": "whole image optimized, RGB clipped to [0,1] after each step",
        "image_dimensions": [256, 256], "direction_random_seed": 20261205,
        "model_weights_sha256": digest(WEIGHTS), "cav_index_sha256": digest(CAV_DIR / "cav_index.json"),
        "script_sha256": digest(Path(__file__)),
        "measurement": "initial values use unquantized noise; final values use 8-bit saved images",
        "pytorch": str(torch.__version__),
    }
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
