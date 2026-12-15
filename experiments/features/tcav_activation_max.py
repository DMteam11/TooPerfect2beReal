"""Visualize layer2 CAV directions by optimizing held-out pilot face images."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_erosion, laplace
from skimage.color import rgb2gray
import torch

from data.manifest import load_manifest, load_rgb_image
from experiments.features.face_skin import FaceSkinSegmenter
from experiments.features.skin import compute_skin_roi, measure_skin
from experiments.features.tcav_activations import FILTER_PARAMETERS, digest, read_rows
from experiments.features.tcav_test import CAV_DIR, WEIGHTS
from experiments.occlusion.roi import CONFIG_PATH, load_config
from models.cnndetection import CNNDetection

OUT = Path("results/tcav_activation_max")
SEED = 20261205
STEPS = 80
EPSILON = 0.08


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    samples = {s.sample_id:s for s in load_manifest(Path("data/pilot_manifest.csv"), "pilot")}
    eligible = [r for r in read_rows(CAV_DIR / "split.csv")
                if r["eligible"] == "True" and r["split"] == "heldout"]
    selected = [next(r for r in eligible if r["subset"] == subset)
                for subset in ("ffhq", "wiki", "stylegan", "text2img")]
    model = CNNDetection(weights_path=WEIGHTS, device="cpu")
    model.model.requires_grad_(False)
    segmenter = FaceSkinSegmenter()
    config = load_config(CONFIG_PATH)
    index = json.loads((CAV_DIR / "cav_index.json").read_text())
    entries = {r["name"]:r for r in index["cavs"]}
    directions = {}
    for method in ("frequency", "bilateral"):
        name = f"layer2/mixed/{method}"
        path = CAV_DIR / f"layer2_mixed_{method}_cav.npz"
        if digest(path) != entries[name]["cav_sha256"]:
            raise ValueError(f"Frozen CAV mismatch: {name}")
        with np.load(path) as archive:
            directions[method] = torch.tensor(archive["cav"], dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    random = rng.standard_normal(512)
    directions["random"] = torch.tensor(random / np.linalg.norm(random), dtype=torch.float32)
    results = []
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    mean = torch.tensor([.485,.456,.406])[None,:,None,None]
    std = torch.tensor([.229,.224,.225])[None,:,None,None]
    captured = {}

    def hook(_module, _inputs, output):
        captured["activation"] = output.mean(dim=(-2,-1))

    handle = model.model.layer2.register_forward_hook(hook)
    try:
        for row in selected:
            sample = samples[row["sample_id"]]
            rgb = load_rgb_image(sample.path)
            roi = compute_skin_roi(rgb, sample.sample_id, config)
            if roi.roi_failed:
                raise ValueError(f"Pilot ROI failed for {sample.sample_id}")
            visible = segmenter.visible_skin(rgb)
            metrics, forehead = measure_skin(rgb, roi, visible)
            mask = (roi.masks["cheeks"] & visible) | forehead
            alpha = np.clip((distance_transform_edt(mask)-1)/6,0,1).astype(np.float32)
            if metrics["forehead_laplacian_variance"] is None or (alpha>.9).sum()<300:
                raise ValueError(f"Insufficient skin for {sample.sample_id}")
            original = torch.tensor(rgb.copy(), dtype=torch.float32).permute(2,0,1)[None] / 255
            alpha_t = torch.tensor(alpha)[None,None]
            original_lum = rgb2gray(rgb).astype(np.float32)
            interior = binary_erosion(alpha > .9)
            before_var = float(laplace(original_lum)[interior].var())

            def forward(image):
                logits = model.forward_logits((image-mean)/std)
                return logits, captured["activation"]

            with torch.no_grad():
                original_logit, activation = forward(original)
                baseline = activation.detach()
            tiles = [("original", rgb)]
            for method in ("frequency", "bilateral"):
                params = FILTER_PARAMETERS[method]["strong"]
                if method == "frequency":
                    fine, coarse = params
                    change = gaussian_filter(original_lum,coarse)-gaussian_filter(original_lum,fine)
                else:
                    change = cv2.bilateralFilter(original_lum,*params)-original_lum
                filtered = np.clip(np.rint(rgb + 255 * alpha[...,None] * change[...,None]),0,255).astype(np.uint8)
                tiles.append((f"{method} filter", filtered))
            for method, vector in directions.items():
                for sign in ((1,-1) if method == "frequency" else (1,)):
                    delta = torch.zeros_like(original, requires_grad=True)
                    optimizer = torch.optim.Adam([delta],lr=.02)
                    for step in range(STEPS):
                        optimizer.zero_grad()
                        image = torch.clamp(original + alpha_t * delta,-0.,1.)
                        _, act = forward(image)
                        projection = ((act-baseline)*vector).sum()
                        perturbation = alpha_t * delta
                        tv = (perturbation[:,:,:,1:]-perturbation[:,:,:,:-1]).square().mean()
                        tv += (perturbation[:,:,1:,:]-perturbation[:,:,:-1,:]).square().mean()
                        loss = -sign*projection + 2*perturbation.square().mean() + 4*tv
                        loss.backward()
                        optimizer.step()
                        with torch.no_grad():
                            delta.clamp_(-EPSILON,EPSILON)
                    with torch.no_grad():
                        output = torch.clamp(original + alpha_t * delta,0,1)
                    image = (output[0].permute(1,2,0).numpy()*255).round().astype(np.uint8)
                    if np.any(image[alpha==0] != rgb[alpha==0]):
                        raise ValueError("Unexpected edit outside mask")
                    quant = torch.tensor(image.copy(),dtype=torch.float32).permute(2,0,1)[None]/255
                    with torch.no_grad():
                        logit, act = forward(quant)
                    var = float(laplace(rgb2gray(image))[interior].var())
                    projection = float(((act-baseline)*vector).sum())
                    name = f"{method}_{'plus' if sign>0 else 'minus'}"
                    Image.fromarray(image).save(OUT/f"{sample.sample_id}_{name}.png")
                    tiles.append((name.replace("_"," "), image))
                    results.append({"sample_id":sample.sample_id, "subset":row["subset"],"direction":name,
                                    "cav_projection_change":projection, "fake_logit_change":float(logit-original_logit),
                                    "laplacian_ratio":var/before_var,
                                    "mean_abs_rgb_change":float(np.abs(image.astype(float)-rgb).mean()),
                                    "max_abs_rgb_change":int(np.abs(image.astype(int)-rgb).max())})
            width,height=rgb.shape[1],rgb.shape[0]
            panel=Image.new("RGB",(width*len(tiles),(height+30)),"white")
            draw=ImageDraw.Draw(panel)
            for i,(label,img) in enumerate(tiles):
                draw.text((i*width+5,6),label,fill="black",font=font)
                panel.paste(Image.fromarray(img),(i*width,30))
            panel.save(OUT/f"{sample.sample_id}_comparison.png")
            print(f"Completed {sample.sample_id} ({row['subset']})",flush=True)
    finally:
        handle.remove()
    with (OUT/"measurements.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    info={"seed":SEED,"steps":STEPS,"adam_lr":.02,"epsilon_rgb":EPSILON,"l2_weight":2,
          "delta_tv_weight":4,"selected":[r["sample_id"] for r in selected],
          "sample_selection":"first eligible held-out pilot per subset sorted by saved split",
          "cav_index_sha256":digest(CAV_DIR/"cav_index.json"),"weights_sha256":digest(WEIGHTS),
          "pilot_manifest_sha256":digest(Path("data/pilot_manifest.csv")),
          "script_sha256":digest(Path(__file__)), "target":"spatial-mean layer2 activation dot normalized CAV",
          "random_vector_seed":SEED,"image_domain":"RGB 0..1"}
    (OUT/"run_info.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    main()
