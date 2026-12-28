"""Grad-CAM, Integrated Gradients and LIME artifacts."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from data.manifest import Sample, load_rgb_image
from experiments.xai.integrated_gradients import (
    BASELINE_PIXELS, BLUR_RADIUS, baseline_image, integrated_gradients, project_attribution,
)
from experiments.xai.lime_image import explain_lime
from models.base import ExplainableFaceDetector, FaceDetector


IG_DISPLAY_NORMALIZATION = "per-image 98th percentile of nonzero absolute attribution; shared by both signs, clipped"


def grad_cam(model, image, layer):
    """Return raw positive attribution in input-image coordinates and the fake logit."""
    import torch
    from torch.nn.functional import interpolate

    activations = []
    with torch.enable_grad():
        model_input = model.preprocess_tensor(image).detach().requires_grad_()
        with layer.register_forward_hook(lambda _layer, _args, output: activations.append(output)):
            logits = model.forward_logits(model_input)
        if logits.shape != (1,) or not torch.isfinite(logits).all().item():
            raise ValueError("Grad-CAM expects one finite fake logit")
        if len(activations) != 1 or not isinstance(activations[0], torch.Tensor):
            raise ValueError("Grad-CAM target must produce one tensor per forward pass")
        feature = activations[0]
        if feature.ndim != 4 or feature.shape[0] != 1:
            raise ValueError("Grad-CAM expects a spatial activation shaped N × C × H × W")
        gradient, = torch.autograd.grad(logits[0], feature)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        native_cam = (weights * feature).sum(dim=1, keepdim=True).relu()
        # Both supported adapters use the full frame. Resize in those coordinates.
        image_cam = interpolate(
            native_cam, size=image.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        if not torch.isfinite(image_cam).all().item():
            raise ValueError("Grad-CAM produced non-finite attribution")
        return (
            image_cam.detach().cpu().numpy(),
            float(logits[0].detach()),
            float(logits[0].detach().sigmoid()),
            tuple(native_cam.shape[-2:]),
        )


def _save_artifacts(image, cam, directory, *, signed=False):
    directory.mkdir(parents=True, exist_ok=True)
    magnitude = np.abs(cam) if signed else cam
    peak = float(magnitude.max())
    scale = float(np.percentile(magnitude[magnitude > 0], 98)) if signed and peak > 0 else peak
    strength = np.clip(cam / scale, -1, 1) if scale > 0 else np.zeros_like(cam)
    if signed:
        palette = np.array([[22, 127, 226], [235, 235, 235], [225, 58, 35]])
        stops = (-1.0, 0.0, 1.0)
    else:
        palette = np.array([[29, 15, 45], [155, 42, 84], [233, 91, 45], [255, 234, 135]])
        stops = (0.0, 0.33, 0.66, 1.0)
    color = np.stack([np.interp(strength, stops, channel) for channel in palette.T], axis=-1)
    alpha = 0.70 * np.abs(strength[..., None])
    overlay = np.rint((1 - alpha) * image + alpha * color).astype(np.uint8)
    Image.fromarray(image).save(directory / "original.png")
    Image.fromarray(np.rint(color).astype(np.uint8)).save(directory / "heatmap.png")
    Image.fromarray(overlay).save(directory / "overlay.png")
    np.save(directory / "attribution.npy", cam, allow_pickle=False)
    if signed:
        return "attribution" if peak > 0 else "zero_attribution"
    return "positive" if peak > 0 else "no_positive_attribution"


def run(
    model: FaceDetector,
    samples: list[Sample],
    output_dir: Path,
    *,
    settings: dict | None = None,
) -> None:
    if not isinstance(model, ExplainableFaceDetector):
        raise ValueError("XAI requires an explainable detector")
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError("xai settings must be an object")
    if not samples:
        raise ValueError("XAI needs at least one sample")
    method = settings.get("method", "gradcam")
    if method == "gradcam":
        if model.name not in {"cnndetection", "syntheticsight"}:
            raise ValueError("Grad-CAM currently supports CNNDetection and SyntheticSight")
        if set(settings) - {"method", "layer"}:
            raise ValueError("Grad-CAM accepts an optional layer")
        layer_name = settings.get("layer", "layer4")
        if layer_name not in ("layer3", "layer4"):
            raise ValueError("Grad-CAM layer must be layer3 or layer4")
        layer = model.get_target_layers()[layer_name]
        settings_id = f"gradcam_fake_logit_{layer_name}_v1"
        method_settings = {
            "layer": layer_name, "baseline": None, "positive_only": True,
            "display_normalization": "per-image positive maximum; zero stays zero",
        }
    elif method == "ig":
        if model.name not in {"cnndetection", "syntheticsight", "univfd"}:
            raise ValueError("IG image alignment supports the three shared model adapters")
        if set(settings) - {"method", "baseline", "steps", "batch_size"}:
            raise ValueError("IG accepts baseline, steps and batch_size")
        baseline = settings.get("baseline", "blur")
        steps = settings.get("steps", 48)
        batch_size = settings.get("batch_size", 1)
        if not isinstance(baseline, str) or baseline not in {"blur", *BASELINE_PIXELS}:
            raise ValueError("IG baseline must be blur, gray or black")
        if type(steps) is not int or steps < 2 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("IG needs integer steps >= 2 and batch_size >= 1")
        settings_id = f"ig_fake_logit_{baseline}_gauss{steps}_batch{batch_size}_v1"
        method_settings = {
            "baseline": baseline,
            "steps": steps, "batch_size": batch_size, "quadrature": "Gauss–Legendre",
            "positive_only": False, "channel_reduction": "signed sum of RGB contributions",
            "display_normalization": IG_DISPLAY_NORMALIZATION,
            "completeness": "native CHW sum minus the endpoint logit difference",
        }
        if baseline == "blur":
            method_settings["baseline_gaussian_radius_px"] = BLUR_RADIUS
        else:
            method_settings["baseline_rgb"] = [BASELINE_PIXELS[baseline]] * 3
    elif method == "lime":
        if set(settings) - {"method", "samples", "segments", "seed", "batch_size"}:
            raise ValueError("LIME accepts samples, segments, seed and batch_size")
        count, segments = settings.get("samples", 1024), settings.get("segments", 40)
        seed, batch_size = settings.get("seed", 2026), settings.get("batch_size", 8)
        if any(type(value) is not int for value in (count, segments, seed, batch_size)):
            raise ValueError("LIME settings must be integers")
        if count < 2 or segments < 2 or seed < 0 or seed >= 2**32 or batch_size < 1:
            raise ValueError("Invalid LIME sample count, segment count, seed or batch size")
        settings_id = f"lime_fake_score_slic{segments}_n{count}_seed{seed}_batch{batch_size}_v1"
        method_settings = {
            "target": "score_fake",
            "baseline": "mean RGB of each masked superpixel",
            "samples": count, "segments_requested": segments, "seed": seed,
            "batch_size": batch_size, "positive_only": False,
            "input_support": "shared center crop up to 224 × 224; exterior held constant",
            "segmentation": "SLIC, compactness=10", "distance": "cosine",
            "display_normalization": IG_DISPLAY_NORMALIZATION,
        }
    else:
        raise ValueError("xai method must be gradcam, ig or lime")

    rows = []
    for index, sample in enumerate(samples, start=1):
        image = load_rgb_image(sample.path)
        start = perf_counter()
        if method == "gradcam":
            cam, logit, score, native_shape = grad_cam(model, image, layer)
            metrics = {"fake_logit": logit, "score_fake": score,
                       "native_cam_height": native_shape[0], "native_cam_width": native_shape[1]}
        elif method == "ig":
            native, metrics = integrated_gradients(
                model, image, baseline=baseline, steps=steps, batch_size=batch_size
            )
            cam, (left, top, right, bottom) = project_attribution(model.name, native, image.shape)
            metrics.update(input_left=left, input_top=top, input_right=right,
                           input_bottom=bottom, attribution_elapsed_seconds=perf_counter() - start)
        else:
            cam, regions, weights, metrics = explain_lime(
                model, image, samples=count, segments=segments, seed=seed, batch_size=batch_size
            )
            metrics["attribution_elapsed_seconds"] = perf_counter() - start
        relative = Path(settings_id) / f"{index:04d}"
        status = _save_artifacts(image, cam, output_dir / relative, signed=method != "gradcam")
        if method == "ig":
            metrics["native_attribution_path"] = (relative / "attribution_chw.npy").as_posix()
            metrics["baseline_path"] = (relative / "baseline.png").as_posix()
            np.save(output_dir / metrics["native_attribution_path"], native.cpu().numpy(),
                    allow_pickle=False)
            Image.fromarray(baseline_image(image, baseline)).save(output_dir / metrics["baseline_path"])
            print(f"IG {model.name} {index}/{len(samples)} {sample.sample_id}: "
                  f"{metrics['attribution_elapsed_seconds']:.1f}s", flush=True)
        elif method == "lime":
            metrics["superpixels_path"] = (relative / "superpixels.npy").as_posix()
            metrics["coefficients_path"] = (relative / "coefficients.json").as_posix()
            np.save(output_dir / metrics["superpixels_path"], regions, allow_pickle=False)
            (output_dir / metrics["coefficients_path"]).write_text(
                json.dumps({int(k): float(v) for k, v in weights.items()}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"LIME {model.name} {index}/{len(samples)} {sample.sample_id}: "
                  f"{metrics['attribution_elapsed_seconds']:.1f}s", flush=True)
        rows.append({
            "sample_id": sample.sample_id, "model": model.name, "method": method,
            "settings_id": settings_id, "artifact_path": (relative / "overlay.png").as_posix(),
            "original_path": (relative / "original.png").as_posix(),
            "heatmap_path": (relative / "heatmap.png").as_posix(),
            "attribution_path": (relative / "attribution.npy").as_posix(),
            "label": sample.label, "source": sample.source, "split": sample.split,
            "generator": sample.generator, **metrics, "status": status,
        })
    with (output_dir / "heatmap_index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    xai_settings = {
        "settings_id": settings_id, "method": method, "target": "fake_logit",
        **method_settings,
        "overlay_opacity": 0.70, "attribution_coordinates": "EXIF-corrected input image RGB",
    }
    (output_dir / "xai_settings.json").write_text(
        json.dumps(xai_settings, indent=2) + "\n", encoding="utf-8"
    )

