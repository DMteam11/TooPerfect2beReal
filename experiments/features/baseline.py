"""Exploratory facial-feature baseline classifiers (Skin, Geometry, Combined, Pose).

Reproduces WEI's facial feature baseline experiment using DA's facial feature
definitions (`face_features_v1`, `roi_v1`) on the shared pilot/test manifests.

Subcommands (run from the repository root):
    python -m experiments.features.baseline landmarks --work-dir results/feature_baseline
    python -m experiments.features.baseline extract   --work-dir results/feature_baseline
    python -m experiments.features.baseline fit       --work-dir results/feature_baseline
    python -m experiments.features.baseline report    --work-dir results/feature_baseline
    python -m experiments.features.baseline verify    --work-dir results/feature_baseline
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PILOT_MANIFEST = REPO_ROOT / "data" / "pilot_manifest.csv"
DEFAULT_TEST_MANIFEST = REPO_ROOT / "data" / "test_manifest.csv"
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_FORMAL_RESULTS = REPO_ROOT / "docs" / "validation" / "formal_results"
DEFAULT_FEATURES_STATS = REPO_ROOT / "docs" / "validation" / "features_stats"

SEED = 2026
COMPARISONS = [
    "ffhq vs stylegan",
    "wiki vs text2img",
    "wiki vs inpainting",
    "all",
]
MODEL_ORDER = [
    "Skin_LR",
    "Geometry_LR",
    "Combined_LR",
    "Skin_XGB",
    "Geometry_XGB",
    "Combined_XGB",
    "Pose_LR",
    "Pose_XGB",
    "syntheticsight",
    "cnndetection",
    "univfd",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_manifests(pilot_manifest: Path, test_manifest: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    pilot_rows = _read_csv(pilot_manifest)
    test_rows = _read_csv(test_manifest)
    all_rows = pilot_rows + test_rows
    if len({r["sample_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate sample_id across pilot and test manifests.")
    return pilot_rows, test_rows


def _resolve_image_path(data_root: Path, rel_path: str) -> Path:
    candidate = data_root / rel_path
    if candidate.is_file():
        return candidate
    repo_candidate = REPO_ROOT / rel_path
    if repo_candidate.is_file():
        return repo_candidate
    raise FileNotFoundError(f"Image not found under {data_root} or {REPO_ROOT}: {rel_path}")


def cmd_landmarks(args: argparse.Namespace) -> None:
    import torch
    from experiments.occlusion.roi import detect_face, load_config

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    cfg = load_config(args.roi_config) if args.roi_config else load_config()
    if args.device:
        cfg["landmarks"]["device"] = args.device

    pilot_rows, test_rows = _load_manifests(args.pilot_manifest, args.test_manifest)
    rows = pilot_rows + test_rows
    points_dir = args.work_dir / "points"
    points_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    for idx, row in enumerate(rows, start=1):
        out_path = points_dir / f"{row['sample_id']}.npz"
        if out_path.exists():
            continue
        img = np.array(Image.open(_resolve_image_path(args.data_root, row["path"])).convert("RGB"))
        lm, _, _, reason = detect_face(img, cfg)
        np.savez(
            out_path,
            lm=lm if lm is not None else np.empty((0, 2)),
            reason=reason or "",
            digest=hashlib.sha256(img.tobytes()).hexdigest(),
        )
        if idx == 1 or idx % 100 == 0 or idx == len(rows):
            print(f"landmarks {idx}/{len(rows)} ({time.time() - start:.1f}s)", flush=True)


def cmd_extract(args: argparse.Namespace) -> None:
    import experiments.features.face_skin as fs
    from experiments.features.face_geometry import (
        PROPORTION_NAMES,
        ProportionReference,
        facial_ratios,
        measure_geometry,
    )
    from experiments.features.pose import pose_from_landmarks
    from experiments.features.skin import SkinROI, build_masks, measure_skin
    from experiments.occlusion.roi import load_config

    if args.skin_model:
        fs.MODEL_PATH = args.skin_model
    segmenter = fs.FaceSkinSegmenter()
    cfg = load_config(args.roi_config) if args.roi_config else load_config()

    pilot_rows, test_rows = _load_manifests(args.pilot_manifest, args.test_manifest)
    rows = pilot_rows + test_rows
    points_dir = args.work_dir / "points"
    cached_dir = args.work_dir / "cached"
    cached_dir.mkdir(parents=True, exist_ok=True)

    def load_point(row: dict[str, str]):
        p = points_dir / f"{row['sample_id']}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing landmark cache: {p}. Run 'landmarks' first.")
        with np.load(p) as z:
            return z["lm"], str(z["reason"]), str(z["digest"])

    pilot_real_ratios = []
    for row in pilot_rows:
        if row["label"] == "0":
            lm, err, _ = load_point(row)
            if not err:
                r = facial_ratios(lm)
                if r is not None:
                    pilot_real_ratios.append(r)
    ref = ProportionReference.fit(pilot_real_ratios)

    out_records = []
    for idx, row in enumerate(rows, start=1):
        sid = row["sample_id"]
        cache_file = cached_dir / f"{sid}.json"
        if not cache_file.exists():
            lm, err, digest = load_point(row)
            rec: dict[str, object] = {"sample_id": sid, "reason": err, "digest": digest}
            if not err:
                img = np.array(Image.open(_resolve_image_path(args.data_root, row["path"])).convert("RGB"))
                masks = build_masks(lm, cfg, *img.shape[:2])
                skin_roi = SkinROI(sid, lm, masks, None)
                skin_metrics, _ = measure_skin(img, skin_roi, segmenter.visible_skin(img))
                rec.update(skin_metrics)
                rec.update(measure_geometry(img, lm, ~masks["background"], ref))
                rec.update(pose_from_landmarks(lm))
                ratios = facial_ratios(lm)
                if ratios is not None:
                    rec.update(zip(PROPORTION_NAMES, ratios))
            cache_file.write_text(json.dumps(rec, default=float), encoding="utf-8")
        out_records.append(json.loads(cache_file.read_text(encoding="utf-8")))
        if idx % 500 == 0 or idx == len(rows):
            print(f"extract {idx}/{len(rows)}", flush=True)

    all_keys = dict.fromkeys(k for rec in out_records for k in rec)
    _save_csv(args.work_dir / "features.csv", [all_keys | rec for rec in out_records])
    print(f"Wrote {len(out_records)} rows to {args.work_dir / 'features.csv'}", flush=True)


def cmd_fit(args: argparse.Namespace) -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    from experiments.features.face_geometry import PROPORTION_NAMES, ProportionReference

    pilot_rows, test_rows = _load_manifests(args.pilot_manifest, args.test_manifest)
    n_pilot = len(pilot_rows)
    rows = pilot_rows + test_rows
    cached_dir = args.work_dir / "cached"
    for row in rows:
        cache_file = cached_dir / f"{row['sample_id']}.json"
        if not cache_file.exists():
            raise FileNotFoundError(f"Missing feature cache: {cache_file}. Run 'extract' first.")
        row.update(json.loads(cache_file.read_text(encoding="utf-8")))

    def col(key: str) -> np.ndarray:
        return np.array([r[key] for r in rows])

    def num(key: str) -> np.ndarray:
        return np.array([float(r.get(key) or 0) if r.get(key) is not None else np.nan for r in rows])

    # Union-find grouping across any shared non-empty key to prevent group leakage.
    parent = np.arange(len(rows))

    def find_root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    audit_rows = []
    for key in ["sample_id", "path_orig", "identity_key", "pair_id", "digest", "phash"]:
        a = {r[key] for r in pilot_rows} - {""}
        b = {r[key] for r in test_rows} - {""}
        audit_rows.append({"key": key, "pilot": len(a), "test": len(b), "overlap": len(a & b)})
        seen: dict[str, int] = {}
        for i, val in enumerate(col(key)):
            if val:
                parent[find_root(i)] = find_root(seen.setdefault(val, i))
    _save_csv(args.work_dir / "audit.csv", audit_rows)

    groups = np.array([find_root(i) for i in parent])
    if set(groups[:n_pilot]) & set(groups[n_pilot:]):
        raise AssertionError("Detected cross-split group overlap between pilot and test.")

    y = col("label").astype(int)
    sub = col("subset")
    frontal = num("pose_ok_15") == 1
    ratios = np.column_stack([num(k) for k in PROPORTION_NAMES])
    geo = np.column_stack([ratios, num("shape_symmetry")])
    skin = np.column_stack([np.log(np.maximum(num("skin_smoothness"), 1e-12)), num("skin_tone_uniformity")])
    pose = np.column_stack([num("yaw_dev"), np.abs(num("roll_deg"))])
    ok = np.isfinite(np.column_stack([geo, skin, pose])).all(axis=1)

    pilot_idx = np.where(ok & (col("split") == "pilot"))[0]
    test_idx = np.where(ok & (col("split") == "test"))[0]
    fold = np.full(len(rows), -1)
    scores: dict[str, np.ndarray] = {}

    def fit_and_predict(tr: np.ndarray, va: np.ndarray, final: bool = False) -> None:
        ref = ProportionReference.fit(list(ratios[tr[y[tr] == 0]]))
        typ = np.array([ref.distance(a) if valid else np.nan for a, valid in zip(ratios, ok)])
        if final:
            np.savez(args.work_dir / "reference.npz", mean=ref.mean, factor=ref.factor)
            if len(tr[y[tr] == 0]) == int(np.sum(np.isfinite(num("proportion_typicality")[:n_pilot]) & (y[:n_pilot] == 0))):
                np.testing.assert_allclose(typ[va], num("proportion_typicality")[va], rtol=1e-5)
        g = np.column_stack([geo, typ])
        feature_sets = [
            ("Skin", skin),
            ("Geometry", g),
            ("Combined", np.column_stack([g, skin])),
            ("Pose", pose),
        ]
        pos_weight = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
        for name, x in feature_sets:
            models = [
                (
                    "LR",
                    make_pipeline(
                        StandardScaler(),
                        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
                    ),
                ),
                (
                    "XGB",
                    XGBClassifier(
                        n_estimators=120,
                        max_depth=3,
                        learning_rate=0.05,
                        reg_lambda=2,
                        min_child_weight=5,
                        n_jobs=1,
                        random_state=SEED,
                        scale_pos_weight=pos_weight,
                    ),
                ),
            ]
            for alg, clf in models:
                key = f"{name}_{alg}"
                clf.fit(x[tr], y[tr])
                scores.setdefault(key, np.full(len(rows), np.nan))[va] = clf.predict_proba(x[va])[:, 1]
                if final:
                    if alg == "LR":
                        joblib.dump(clf, args.work_dir / f"{key}.joblib")
                    else:
                        clf.save_model(args.work_dir / f"{key}.json")

    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for f, (a, b) in enumerate(cv.split(pilot_idx, sub[pilot_idx], groups[pilot_idx])):
        tr, va = pilot_idx[a], pilot_idx[b]
        if set(groups[tr]) & set(groups[va]):
            raise AssertionError(f"Group overlap inside CV fold {f}.")
        fold[va] = f
        fit_and_predict(tr, va, final=False)
    if not (fold[pilot_idx] >= 0).all():
        raise AssertionError("Some eligible pilot samples did not receive an OOF fold.")

    fit_and_predict(pilot_idx, test_idx, final=True)

    # Align existing detectors on the same eligible test subset.
    for name in ("syntheticsight", "cnndetection", "univfd"):
        pred_path = args.formal_results / f"{name}_pilot_youden" / "predictions.csv"
        pred = {r["sample_id"]: r for r in _read_csv(pred_path)}
        z = scores[name] = np.full(len(rows), np.nan)
        for i in test_idx:
            r = pred[rows[i]["sample_id"]]
            if int(r["label"]) != y[i]:
                raise AssertionError(f"Label mismatch for {name} sample {rows[i]['sample_id']}")
            z[i] = float(r["score_fake"])

    score_rows = []
    for i, r in enumerate(rows):
        score_rows.append(
            {
                "sample_id": r["sample_id"],
                "split": r["split"],
                "subset": r["subset"],
                "label": r["label"],
                "group": int(groups[i]),
                "fold": int(fold[i]) if fold[i] >= 0 else "",
                "included": int(ok[i]),
                "reason": r["reason"] or ("" if ok[i] else "missing_feature"),
                "frontal": int(frontal[i]) if ok[i] else "",
                **{k: float(v[i]) if np.isfinite(v[i]) else "" for k, v in scores.items()},
            }
        )
    _save_csv(args.work_dir / "scores.csv", score_rows)
    print(f"eligible pilot={len(pilot_idx)} test={len(test_idx)}", flush=True)

    def filter_comparison(idx: np.ndarray, comp: str) -> np.ndarray:
        return idx if comp == "all" else idx[np.isin(sub[idx], comp.split(" vs "))]

    metrics = []
    for split, ii in [("pilot_oof", pilot_idx), ("test", test_idx)]:
        for comp in COMPARISONS:
            for view in ("all", "frontal"):
                ix = filter_comparison(ii, comp)
                if view == "frontal":
                    ix = ix[frontal[ix]]
                yy = y[ix]
                _, gi = np.unique(groups[ix], return_inverse=True)
                ng = int(gi.max() + 1)
                rng = np.random.default_rng(SEED)
                weights = rng.multinomial(ng, np.full(ng, 1 / ng), size=1000) if split == "test" else None
                for k, v in scores.items():
                    if np.isnan(v[ix]).all():
                        continue
                    auc = float(roc_auc_score(yy, v[ix]))
                    lo: float | str = ""
                    hi: float | str = ""
                    if weights is not None:
                        _, rank = np.unique(v[ix], return_inverse=True)
                        # Cluster bootstrap with half credit for ties.
                        vals = []
                        for w in weights:
                            a_cnt = np.bincount(rank[yy == 0], weights=w[gi[yy == 0]], minlength=rank.max() + 1)
                            b_cnt = np.bincount(rank[yy == 1], weights=w[gi[yy == 1]], minlength=rank.max() + 1)
                            if a_cnt.sum() * b_cnt.sum():
                                vals.append(np.dot(a_cnt.cumsum() - 0.5 * a_cnt, b_cnt) / (a_cnt.sum() * b_cnt.sum()))
                        q_lo, q_hi = np.quantile(vals, [0.025, 0.975])
                        lo, hi = float(q_lo), float(q_hi)
                    metrics.append(
                        {
                            "split": split,
                            "comparison": comp,
                            "view": view,
                            "model": k,
                            "real": int(np.sum(yy == 0)),
                            "fake": int(np.sum(yy == 1)),
                            "groups": ng,
                            "auc": auc,
                            "low": lo,
                            "high": hi,
                        }
                    )
    _save_csv(args.work_dir / "metrics.csv", metrics)

    # Cross-check Cliff's delta against Yuzi's feature statistics.
    checks = []
    for suffix in ("", "_frontal"):
        ref_csv = args.features_stats / f"within_source{suffix}.csv"
        for r in _read_csv(ref_csv):
            v = num(r["feature"])
            idx = filter_comparison(np.arange(n_pilot, len(rows)), r["comparison"])
            ix = idx[np.isfinite(v[idx]) & (frontal[idx] if suffix else True)]
            checks.append(
                {
                    "view": "frontal" if suffix else "all",
                    "comparison": r["comparison"],
                    "feature": r["feature"],
                    "n": len(ix),
                    "yuzi_n": int(r["n_real"]) + int(r["n_fake"]),
                    "delta": float(2 * roc_auc_score(y[ix], v[ix]) - 1),
                    "yuzi_delta": r["cliffs_delta_fake_vs_real"],
                }
            )
    _save_csv(args.work_dir / "yuzi_check.csv", checks)
    print(f"Wrote metrics ({len(metrics)}) and yuzi_check ({len(checks)})", flush=True)


def cmd_report(args: argparse.Namespace) -> None:
    pilot_rows, test_rows = _load_manifests(args.pilot_manifest, args.test_manifest)
    manifest_rows = pilot_rows + test_rows
    scores = _read_csv(args.work_dir / "scores.csv")
    if len(scores) != len(manifest_rows) or not all(
        s["sample_id"] == m["sample_id"] for s, m in zip(scores, manifest_rows)
    ):
        raise AssertionError("scores.csv does not align with pilot + test manifests.")
    for s, m in zip(scores, manifest_rows):
        s.update(m)

    pairs = []
    for fake in ("text2img", "inpainting"):
        for view in ("all", "frontal"):
            eligible = [
                v
                for v in scores
                if v["included"] == "1" and v["split"] == "test" and (view == "all" or v["frontal"] == "1")
            ]
            wiki_map = {v["pair_id"]: v for v in eligible if v["subset"] == "wiki"}
            fake_map = {v["pair_id"]: v for v in eligible if v["subset"] == fake}
            ids = sorted(set(wiki_map) & set(fake_map))
            for model in MODEL_ORDER:
                delta = np.array([float(fake_map[i][model]) - float(wiki_map[i][model]) for i in ids])
                pairs.append(
                    {
                        "fake": fake,
                        "view": view,
                        "model": model,
                        "n": len(ids),
                        "wins": int(np.sum(delta > 0)),
                        "ties": int(np.sum(delta == 0)),
                        "concordance": float(np.mean((delta > 0) + 0.5 * (delta == 0))),
                    }
                )
    _save_csv(args.work_dir / "pairs.csv", pairs)
    print(f"Wrote {len(pairs)} paired concordance rows to {args.work_dir / 'pairs.csv'}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    from sklearn.metrics import roc_auc_score

    scores = _read_csv(args.work_dir / "scores.csv")
    features = _read_csv(args.work_dir / "features.csv")
    metrics_path = args.metrics_csv or (args.work_dir / "metrics.csv")
    metrics = _read_csv(metrics_path)

    if len(features) != len(scores):
        raise AssertionError(f"Row count mismatch: features={len(features)} scores={len(scores)}")
    cached_dir = args.work_dir / "cached"
    for v, r in zip(scores, features):
        if v["sample_id"] != r["sample_id"]:
            raise AssertionError(f"sample_id mismatch: {v['sample_id']} != {r['sample_id']}")
        j = json.loads((cached_dir / f"{r['sample_id']}.json").read_text(encoding="utf-8"))
        if not all(str(x) == r[k] for k, x in j.items() if x is not None):
            raise AssertionError(f"Cache mismatch for {r['sample_id']}")

    for m in metrics:
        idx = [
            v
            for v in scores
            if v["included"] == "1"
            and v["split"] == m["split"].split("_")[0]
            and (m["view"] == "all" or v["frontal"] == "1")
            and (m["comparison"] == "all" or v["subset"] in m["comparison"].split())
        ]
        auc = roc_auc_score([int(v["label"]) for v in idx], [float(v[m["model"]]) for v in idx])
        if abs(auc - float(m["auc"])) >= 1e-10:
            raise AssertionError(f"AUC mismatch for {m}: computed={auc} expected={m['auc']}")
    print(f"checks ok {len(metrics)}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Facial feature baseline experiment pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--work-dir", type=Path, required=True, help="Directory for caches, models, and CSV outputs.")
        p.add_argument("--pilot-manifest", type=Path, default=DEFAULT_PILOT_MANIFEST)
        p.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST)

    p_lm = sub.add_parser("landmarks", help="Run roi_v1 landmark detection and cache per-image .npz files.")
    add_common(p_lm)
    p_lm.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p_lm.add_argument("--roi-config", type=Path, default=None)
    p_lm.add_argument("--device", default=None, help="Override roi_v1 device (e.g. cuda or cpu).")
    p_lm.set_defaults(func=cmd_landmarks)

    p_ext = sub.add_parser("extract", help="Extract facial skin, geometry, and pose features from cached landmarks.")
    add_common(p_ext)
    p_ext.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p_ext.add_argument("--roi-config", type=Path, default=None)
    p_ext.add_argument("--skin-model", type=Path, default=None, help="Path to selfie_multiclass_256x256.tflite.")
    p_ext.set_defaults(func=cmd_extract)

    p_fit = sub.add_parser("fit", help="Run cross-split audit, 5-fold Pilot CV, Test fit/eval, and Yuzi delta check.")
    add_common(p_fit)
    p_fit.add_argument("--formal-results", type=Path, default=DEFAULT_FORMAL_RESULTS)
    p_fit.add_argument("--features-stats", type=Path, default=DEFAULT_FEATURES_STATS)
    p_fit.set_defaults(func=cmd_fit)

    p_rep = sub.add_parser("report", help="Compute paired concordance table (pairs.csv).")
    add_common(p_rep)
    p_rep.set_defaults(func=cmd_report)

    p_ver = sub.add_parser("verify", help="Read-only check of caches, features.csv, scores.csv, and metrics.csv.")
    add_common(p_ver)
    p_ver.add_argument("--metrics-csv", type=Path, default=None, help="Optional alternate metrics.csv to verify.")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
