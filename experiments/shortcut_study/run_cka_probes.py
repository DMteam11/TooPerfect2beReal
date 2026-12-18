"""Experiment D: Cross-Architecture Representation Analysis (CKA + Layer-wise Linear Probes) on Test 2,302."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    OUT_DIR,
    REPO_ROOT,
    load_all_images,
    load_models,
    load_test_manifest,
    save_csv,
)


SEED = 2026


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased-style centered Linear CKA between (N, D1) and (N, D2) representations."""
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    # Using Frobenius norm trick: ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    hsic = np.sum(xty * xty)
    norm_x = np.sqrt(np.sum(xtx * xtx))
    norm_y = np.sqrt(np.sum(yty * yty))
    if norm_x == 0.0 or norm_y == 0.0:
        return 0.0
    return float(hsic / (norm_x * norm_y))


def compute_log_laplacian(images: np.ndarray) -> np.ndarray:
    """Compute log(Laplacian variance) on grayscale images as an image-level sharpness/blur target."""
    out = np.empty(len(images), dtype=np.float32)
    for i in range(len(images)):
        gray = (
            0.299 * images[i, :, :, 0].astype(np.float32)
            + 0.587 * images[i, :, :, 1].astype(np.float32)
            + 0.114 * images[i, :, :, 2].astype(np.float32)
        )
        # 4-neighbor discrete Laplacian
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        out[i] = float(np.log(max(float(lap.var()), 1e-12)))
    return out


def build_groups(rows: list[dict[str, str]]) -> np.ndarray:
    parent = np.arange(len(rows))

    def find(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in ("identity_key", "pair_id", "phash"):
        seen: dict[str, int] = {}
        for i, r in enumerate(rows):
            v = r.get(key, "")
            if v:
                parent[find(i)] = find(seen.setdefault(v, i))
    return np.array([find(i) for i in parent])


@torch.inference_mode()
def extract_all_representations(models: dict[str, object], images: np.ndarray) -> dict[str, np.ndarray]:
    reps: dict[str, list[np.ndarray]] = {}
    n = len(images)

    # 1. CNNDetection (ResNet-50)
    cnn = models["cnndetection"]
    buf: dict[str, torch.Tensor] = {}
    hooks = []
    for lname in ("layer1", "layer2", "layer3", "layer4"):
        key = f"cnn_{lname}"
        reps[key] = []
        mod = getattr(cnn.model, lname)
        hooks.append(mod.register_forward_hook(lambda m, inp, out, k=key: buf.__setitem__(k, out.mean(dim=(2, 3)).cpu())))
    mean = torch.tensor([0.485, 0.456, 0.406], device=cnn.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=cnn.device).view(1, 3, 1, 1)
    for start in range(0, n, 64):
        b = images[start : start + 64]
        x = torch.from_numpy(b).to(device=cnn.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = (x - mean) / std
        _ = cnn.forward_logits(x)
        for lname in ("layer1", "layer2", "layer3", "layer4"):
            reps[f"cnn_{lname}"].append(buf[f"cnn_{lname}"].numpy().astype(np.float32))
    for h in hooks:
        h.remove()
    print("Extracted CNNDetection layers", flush=True)

    # 2. SyntheticSight (ResNet-50 + MLP head)
    synth = models["syntheticsight"]
    buf.clear()
    hooks = []
    for lname in ("layer1", "layer2", "layer3", "layer4"):
        key = f"synth_{lname}"
        reps[key] = []
        mod = getattr(synth.model, lname)
        hooks.append(mod.register_forward_hook(lambda m, inp, out, k=key: buf.__setitem__(k, out.mean(dim=(2, 3)).cpu())))
    reps["synth_fc_hidden"] = []
    hooks.append(synth.model.fc[2].register_forward_hook(lambda m, inp, out: buf.__setitem__("synth_fc_hidden", out.cpu())))
    tf = synth.transform
    for start in range(0, n, 64):
        b = images[start : start + 64]
        x = torch.stack([tf(Image.fromarray(im)) for im in b]).to(synth.device)
        _ = synth.forward_logits(x)
        for k in ("synth_layer1", "synth_layer2", "synth_layer3", "synth_layer4", "synth_fc_hidden"):
            reps[k].append(buf[k].numpy().astype(np.float32))
    for h in hooks:
        h.remove()
    print("Extracted SyntheticSight layers", flush=True)

    # 3. UnivFD (CLIP ViT-L/14)
    univ = models["univfd"]
    buf.clear()
    hooks = []
    vit_blocks = [5, 11, 17, 23]
    for bidx in vit_blocks:
        key = f"univ_block{bidx:02d}"
        reps[key] = []
        mod = univ.clip_model.visual.transformer.resblocks[bidx]
        # CLIP resblock output has shape (L, N, D); CLS token is index 0
        hooks.append(mod.register_forward_hook(lambda m, inp, out, k=key: buf.__setitem__(k, out[0].cpu())))
    reps["univ_clip_embed"] = []
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=univ.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=univ.device).view(1, 3, 1, 1)
    for start in range(0, n, 32):
        b = images[start : start + 32, 16:240, 16:240, :]
        x = torch.from_numpy(b).to(device=univ.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = (x - mean) / std
        emb = univ.clip_model.encode_image(x).cpu().numpy().astype(np.float32)
        reps["univ_clip_embed"].append(emb)
        for bidx in vit_blocks:
            k = f"univ_block{bidx:02d}"
            reps[k].append(buf[k].numpy().astype(np.float32))
    for h in hooks:
        h.remove()
    print("Extracted UnivFD ViT layers", flush=True)

    return {k: np.concatenate(v, axis=0) for k, v in reps.items()}


def probe_classification(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in cv.split(x, y, groups):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=500, class_weight="balanced", random_state=SEED),
        )
        clf.fit(x[tr], y[tr])
        oof[va] = clf.predict_proba(x[va])[:, 1]
    return float(roc_auc_score(y, oof))


def probe_regression(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    cv = GroupKFold(n_splits=5)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in cv.split(x, y, groups):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        reg.fit(x[tr], y[tr])
        oof[va] = reg.predict(x[va])
    return float(r2_score(y, oof))


def main() -> None:
    t0 = time.time()
    rows = load_test_manifest()
    images = load_all_images(rows)
    models = load_models(device="cuda")
    reps = extract_all_representations(models, images)

    layer_names = list(reps.keys())
    print(f"Computing {len(layer_names)}x{len(layer_names)} Linear CKA matrix...", flush=True)
    cka_rows = []
    for i, a in enumerate(layer_names):
        row = {"layer": a}
        for j, b in enumerate(layer_names):
            val = 1.0 if i == j else linear_cka(reps[a], reps[b])
            row[b] = round(val, 4)
        cka_rows.append(row)
    save_csv(OUT_DIR / "cka_matrix.csv", cka_rows)
    print(f"Saved CKA matrix in {time.time() - t0:.1f}s", flush=True)

    # Targets for layer-wise linear probes
    y_label = np.array([int(r["label"]) for r in rows])
    subs = np.array([r["subset"] for r in rows])
    groups = build_groups(rows)
    sharpness = compute_log_laplacian(images)

    # Load frontal pose labels from repo's pose.csv
    pose_map: dict[str, int] = {}
    pose_csv = REPO_ROOT / "docs" / "validation" / "pose" / "pose.csv"
    with pose_csv.open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            val = (r.get("pose_ok_15") or "").strip()
            if val:
                pose_map[r["sample_id"]] = 1 if float(val) >= 0.5 else 0
    pose_valid = np.array([r["sample_id"] in pose_map for r in rows])
    y_pose = np.array([pose_map.get(r["sample_id"], -1) for r in rows])

    idx_sg = np.isin(subs, ("ffhq", "stylegan"))
    idx_t2i = np.isin(subs, ("wiki", "text2img"))
    idx_inp = np.isin(subs, ("wiki", "inpainting"))
    idx_real = np.isin(subs, ("ffhq", "wiki"))
    y_real_src = (subs[idx_real] == "wiki").astype(int)

    probe_rows = []
    for lname in layer_names:
        x = reps[lname]
        tp = time.time()
        rec = {
            "layer": lname,
            "dim": x.shape[1],
            "auc_stylegan": round(probe_classification(x[idx_sg], y_label[idx_sg], groups[idx_sg]), 4),
            "auc_text2img": round(probe_classification(x[idx_t2i], y_label[idx_t2i], groups[idx_t2i]), 4),
            "auc_inpainting": round(probe_classification(x[idx_inp], y_label[idx_inp], groups[idx_inp]), 4),
            "auc_real_source_ffhq_vs_wiki": round(probe_classification(x[idx_real], y_real_src, groups[idx_real]), 4),
            "r2_sharpness_log_lap": round(probe_regression(x, sharpness, groups), 4),
            "auc_pose_frontal": round(probe_classification(x[pose_valid], y_pose[pose_valid], groups[pose_valid]), 4),
        }
        probe_rows.append(rec)
        print(
            f"[Probe {lname}] ({time.time() - tp:.1f}s) "
            f"SG={rec['auc_stylegan']:.3f} T2I={rec['auc_text2img']:.3f} INP={rec['auc_inpainting']:.3f} | "
            f"RealSrc={rec['auc_real_source_ffhq_vs_wiki']:.3f} BlurR2={rec['r2_sharpness_log_lap']:.3f} Pose={rec['auc_pose_frontal']:.3f}",
            flush=True,
        )

    save_csv(OUT_DIR / "layer_probes.csv", probe_rows)
    print(f"ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
