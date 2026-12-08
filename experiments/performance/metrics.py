"""YUZI 第二階段：三模型效能指標、95% 信賴區間、模型差異與 FP/FN 清單。

從專案根目錄執行：

    python -m experiments.performance.metrics
    python -m experiments.performance.metrics --bootstrap 200      # 快速試跑

輸入（預設為 repo 內的正式結果）
    data/test_manifest.csv
    docs/validation/formal_results/<model>/predictions.csv            官方門檻
    docs/validation/formal_results/<model>_pilot_youden/predictions.csv   pilot Youden 門檻
兩組的 score_fake 相同，只有門檻不同；AUC 與門檻無關。

輸出（results/performance/，results/ 不進 git）
    metrics_long.csv      每列 = model × threshold_id × group × metric，含估計值與 95% CI
    metrics_summary.md    報告用的主要表格
    auc_differences.csv   同一批樣本上兩兩模型的 AUC 差與 95% CI（配對 bootstrap）
    error_cases.csv       FP/FN 清單（INTERFACE_CONTRACT §5 格式），交給 WEI
    run_info.json         輸入檔 SHA-256、seed、bootstrap 次數

分組（每組都同時有真圖和假圖）
    GAN             FFHQ (140k) vs StyleGAN
    DFF_text2img    wiki vs SD text2img
    DFF_inpainting  wiki vs SD inpainting
    DFF_all         wiki vs 兩種 SD（與 DA 的 comparison 表一致）
    overall         全部 2500 張
    *_wiki420       同上，但 wiki 只留原圖 chroma 4:2:0 的照片（壓縮格式敏感度檢查）

信賴區間：分群 bootstrap，以 identity_key 為抽樣單位。
DFF 同一張照片的 wiki / text2img / inpainting 會一起被抽到，140k 每張圖各自一群；
GAN 的真、假兩類分層抽樣。所有模型共用同一組 bootstrap 樣本，所以模型差異是配對比較。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("cnndetection", "syntheticsight", "univfd")
THRESHOLD_DIRS = {"official": "{model}", "pilot_youden": "{model}_pilot_youden"}

GROUPS = {
    "GAN": ["ffhq", "stylegan"],
    "DFF_text2img": ["wiki", "text2img"],
    "DFF_inpainting": ["wiki", "inpainting"],
    "DFF_all": ["wiki", "text2img", "inpainting"],
    "overall": ["ffhq", "stylegan", "wiki", "text2img", "inpainting"],
}
THRESHOLD_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity",
                     "f1", "fpr", "fnr")
SCORE_METRICS = ("roc_auc", "average_precision")
COUNT_FIELDS = ("tp", "fp", "tn", "fn")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ data
def load(manifest_path: Path, results_dir: Path):
    man = pd.read_csv(manifest_path, dtype={"pair_id": str, "jpeg_subsampling": str},
                      keep_default_na=False)
    man["label"] = man["label"].astype(int)
    frames, files = [], {}
    for model in MODELS:
        for tid, pattern in THRESHOLD_DIRS.items():
            path = results_dir / pattern.format(model=model) / "predictions.csv"
            p = pd.read_csv(path, keep_default_na=False)
            if not p.sample_id.is_unique:
                raise ValueError(f"{path} 的 sample_id 重複")
            missing = set(man.sample_id) - set(p.sample_id)
            if missing:
                raise ValueError(f"{path} 缺少清單中的 {len(missing)} 個 sample_id")
            # 既有分數對應原始 2,500 張批次；現行清單（140k 稽核後）是它的子集，只保留清單內的列
            dropped = len(p) - int(p.sample_id.isin(man.sample_id).sum())
            p = p[p.sample_id.isin(man.sample_id)]
            if (p.model != model).any():
                raise ValueError(f"{path} 的 model 欄不是 {model}")
            check = p.merge(man[["sample_id", "label"]], on="sample_id", suffixes=("", "_m"))
            if (check.label.astype(int) != check.label_m).any():
                raise ValueError(f"{path} 的 label 與清單不一致")
            p = p.assign(threshold_id=tid, threshold=p.threshold.astype(float),
                         score_fake=p.score_fake.astype(float))
            frames.append(p[["sample_id", "model", "threshold_id", "threshold", "score_fake"]])
            files[f"{model}/{tid}"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
                                       "rows_in_file": int(len(p) + dropped), "rows_used": int(len(p))}
    pred = pd.concat(frames, ignore_index=True)
    # 同一模型的兩組門檻必須是同一份分數
    wide = pred.pivot_table(index=["model", "sample_id"], columns="threshold_id", values="score_fake")
    if not np.allclose(wide["official"], wide["pilot_youden"], rtol=0, atol=0):
        raise ValueError("official 與 pilot_youden 的 score_fake 不一致")
    return man, pred, files


def group_masks(man: pd.DataFrame) -> dict[str, np.ndarray]:
    masks = {g: man.subset.isin(s).to_numpy() for g, s in GROUPS.items()}
    keep420 = ~((man.subset == "wiki") & (man.jpeg_subsampling != "4:2:0"))
    for g in ("DFF_text2img", "DFF_inpainting", "DFF_all"):
        masks[f"{g}_wiki420"] = masks[g] & keep420.to_numpy()
    return masks


# --------------------------------------------------------------- metrics
def threshold_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    rec, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, accuracy=div(tp + tn, len(y)),
                balanced_accuracy=(rec + spec) / 2, precision=prec, recall=rec,
                specificity=spec, f1=f1, fpr=1 - spec, fnr=1 - rec)


def score_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    if y.min() == y.max():
        return dict(roc_auc=np.nan, average_precision=np.nan)
    return dict(roc_auc=roc_auc_score(y, s), average_precision=average_precision_score(y, s))


def bootstrap_indices(man: pd.DataFrame, idx: np.ndarray, B: int, rng) -> list[np.ndarray]:
    """Cluster bootstrap on identity_key; 140k strata by subset (real / fake separately)."""
    sub = man.iloc[idx]
    strata = np.where(sub.source.eq("140k"), sub.subset, "DFF")
    plans = []
    for st in np.unique(strata):
        part = sub[strata == st]
        clusters = [idx[np.flatnonzero((strata == st) & (sub.identity_key == k).to_numpy())]
                    for k in part.identity_key.unique()]
        plans.append(clusters)
    out = []
    for _ in range(B):
        rows = []
        for clusters in plans:
            pick = rng.integers(0, len(clusters), len(clusters))
            rows.extend(clusters[i] for i in pick)
        out.append(np.concatenate(rows))
    return out


def ci(values: np.ndarray) -> tuple[float, float]:
    v = values[~np.isnan(values)]
    return (np.nan, np.nan) if len(v) == 0 else tuple(np.percentile(v, [2.5, 97.5]))


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/test_manifest.csv")
    ap.add_argument("--results-dir", default="docs/validation/formal_results")
    ap.add_argument("--out", default="results/performance")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    manifest_path, out = ROOT / args.manifest, ROOT / args.out
    man, pred, files = load(manifest_path, ROOT / args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_all = man.label.to_numpy()
    order = {sid: i for i, sid in enumerate(man.sample_id)}
    scores, preds, thresholds = {}, {}, {}
    for (model, tid), g in pred.groupby(["model", "threshold_id"]):
        g = g.assign(i=g.sample_id.map(order)).sort_values("i")
        scores[model] = g.score_fake.to_numpy()
        thresholds[(model, tid)] = float(g.threshold.iloc[0])
        preds[(model, tid)] = (g.score_fake.to_numpy() >= thresholds[(model, tid)]).astype(int)

    rng = np.random.default_rng(args.seed)
    rows, diffs = [], []
    for group, mask in group_masks(man).items():
        idx = np.flatnonzero(mask)
        boots = bootstrap_indices(man, idx, args.bootstrap, rng)
        n_real, n_fake = int((y_all[idx] == 0).sum()), int((y_all[idx] == 1).sum())
        print(f"{group:28s} real={n_real:4d} fake={n_fake:4d}  bootstrap={len(boots)}", flush=True)
        auc_boot = {}
        for model in MODELS:
            s = scores[model]
            est = score_metrics(y_all[idx], s[idx])
            bs = np.array([[score_metrics(y_all[b], s[b])[m] for m in SCORE_METRICS] for b in boots])
            auc_boot[model] = bs[:, 0]
            for tid in THRESHOLD_DIRS:
                base = dict(model=model, threshold_id=tid, threshold=thresholds[(model, tid)],
                            group=group, n_real=n_real, n_fake=n_fake)
                for k, m in enumerate(SCORE_METRICS):
                    lo, hi = ci(bs[:, k])
                    rows.append(dict(base, metric=m, estimate=est[m], ci_low=lo, ci_high=hi))
                p = preds[(model, tid)]
                tm = threshold_metrics(y_all[idx], p[idx])
                tb = np.array([[threshold_metrics(y_all[b], p[b])[m] for m in THRESHOLD_METRICS] for b in boots])
                for k, m in enumerate(THRESHOLD_METRICS):
                    lo, hi = ci(tb[:, k])
                    rows.append(dict(base, metric=m, estimate=tm[m], ci_low=lo, ci_high=hi))
                for c in COUNT_FIELDS:
                    rows.append(dict(base, metric=c, estimate=tm[c], ci_low=np.nan, ci_high=np.nan))
        for a, b in combinations(MODELS, 2):
            d_est = score_metrics(y_all[idx], scores[a][idx])["roc_auc"] - score_metrics(y_all[idx], scores[b][idx])["roc_auc"]
            d = auc_boot[a] - auc_boot[b]
            lo, hi = ci(d)
            p_two = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            diffs.append(dict(group=group, model_a=a, model_b=b, auc_a_minus_b=d_est,
                              ci_low=lo, ci_high=hi, bootstrap_p=p_two))

    long = pd.DataFrame(rows)
    long.to_csv(out / "metrics_long.csv", index=False)
    diffs = pd.DataFrame(diffs)
    # Holm over the 15 main comparisons (5 groups x 3 pairs); the wiki420 checks separately
    main = ~diffs.group.str.endswith("_wiki420")
    diffs["p_holm"] = np.nan
    diffs.loc[main, "p_holm"] = holm(diffs.loc[main, "bootstrap_p"].to_numpy())
    diffs.loc[~main, "p_holm"] = holm(diffs.loc[~main, "bootstrap_p"].to_numpy())
    diffs["p_resolution"] = 1 / args.bootstrap
    diffs.to_csv(out / "auc_differences.csv", index=False)

    # FP/FN list (contract §5) + extra columns WEI can sort / filter on
    err = []
    for (model, tid), p in preds.items():
        wrong = np.flatnonzero(p != y_all)
        for i in wrong:
            r = man.iloc[i]
            err.append(dict(sample_id=r.sample_id, model=model, label=int(r.label), source=r.source,
                            score_fake=scores[model][i], threshold_id=tid,
                            threshold=thresholds[(model, tid)], predicted_label=int(p[i]),
                            error_type="FP" if r.label == 0 else "FN",
                            subset=r.subset, comparison=r.comparison, generator=r.generator,
                            margin=abs(scores[model][i] - thresholds[(model, tid)])))
    err = pd.DataFrame(err).sort_values(["model", "threshold_id", "error_type", "margin"],
                                        ascending=[True, True, True, False])
    err.to_csv(out / "error_cases.csv", index=False, float_format="%.17g")

    write_summary(long, diffs, err, out, args.bootstrap)
    (out / "run_info.json").write_text(json.dumps(dict(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        manifest=args.manifest, manifest_sha256=sha256(manifest_path), predictions=files,
        bootstrap=args.bootstrap, seed=args.seed,
        ci="percentile 95%; cluster bootstrap on identity_key; 140k stratified by subset",
        prediction_rule="score_fake >= threshold", positive_class="fake (label 1)",
        auc_ties="counted as half (sklearn roc_auc_score)", groups=GROUPS,
        wiki420="wiki restricted to originals with chroma subsampling 4:2:0"), indent=2, ensure_ascii=False))
    print(f"\n輸出：{out.relative_to(ROOT).as_posix()}/")


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p: float, B: int) -> str:
    """A bootstrap p of 0 only means 'smaller than the resolution 1/B'."""
    return f"< {max(1 / B, 0.001):.3g}" if p < max(1 / B, 0.001) else f"{p:.3f}"


def fmt(r) -> str:
    return f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"


def write_summary(long: pd.DataFrame, diffs: pd.DataFrame, err: pd.DataFrame, out: Path, B: int) -> None:
    n_real = int(long.loc[long.group == "overall", "n_real"].iloc[0])
    n_fake = int(long.loc[long.group == "overall", "n_fake"].iloc[0])
    lines = [f"# 三模型效能（正式 test，{n_real + n_fake} 張：{n_real} 真、{n_fake} 假）", "",
             "估計值 [95% CI]；CI 為以 identity_key 分群的 bootstrap。AUC、AP 與門檻無關。", ""]
    main_groups = ["GAN", "DFF_text2img", "DFF_inpainting", "DFF_all", "overall"]
    auc = long[(long.metric == "roc_auc") & (long.threshold_id == "official")]
    lines += ["## ROC-AUC", "", "| 模型 | " + " | ".join(main_groups) + " |",
              "|---|" + "---|" * len(main_groups)]
    for m in MODELS:
        cells = [fmt(auc[(auc.model == m) & (auc.group == g)].iloc[0]) for g in main_groups]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    for tid in THRESHOLD_DIRS:
        lines += ["", f"## 門檻指標（threshold_id = {tid}）", "",
                  "| 模型 | 門檻 | 組別 | Accuracy | Balanced acc. | Precision | Recall | Specificity | F1 | TP | FP | TN | FN |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        t = long[long.threshold_id == tid]
        for m in MODELS:
            for g in main_groups:
                sub = t[(t.model == m) & (t.group == g)].set_index("metric")
                cells = [fmt(sub.loc[k]) for k in ("accuracy", "balanced_accuracy", "precision",
                                                     "recall", "specificity", "f1")]
                cells += [str(int(sub.loc[k, "estimate"])) for k in COUNT_FIELDS]
                lines.append(f"| {m} | {sub.threshold.iloc[0]:.3g} | {g} | " + " | ".join(cells) + " |")
    lines += ["", "## 壓縮格式敏感度（wiki 只留原圖 4:2:0）", "",
              "| 模型 | 組別 | 全部 wiki | 只留 4:2:0 wiki |", "|---|---|---|---|"]
    for m in MODELS:
        for g in ("DFF_text2img", "DFF_inpainting", "DFF_all"):
            a = auc[(auc.model == m) & (auc.group == g)].iloc[0]
            b = auc[(auc.model == m) & (auc.group == f"{g}_wiki420")].iloc[0]
            lines.append(f"| {m} | {g} | {fmt(a)} | {fmt(b)} (real n={b.n_real}) |")
    lines += ["", "## 模型間 AUC 差（配對 bootstrap）", "",
              f"p 值的解析度是 1/{B}；bootstrap 中沒有任何一次方向相反時記為「< 0.001」。"
              "Holm 校正針對 5 個組別 × 3 組模型配對共 15 個比較。", "",
              "| 組別 | A − B | 差 [95% CI] | bootstrap p | Holm p |", "|---|---|---|---|---|"]
    for _, r in diffs[diffs.group.isin(main_groups)].iterrows():
        lines.append(f"| {r.group} | {r.model_a} − {r.model_b} | {r.auc_a_minus_b:+.3f} "
                     f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {fmt_p(r.bootstrap_p, B)} | {fmt_p(r.p_holm, B)} |")
    cnt = err.groupby(["model", "threshold_id", "error_type"]).size().unstack(fill_value=0)
    lines += ["", "## FP/FN 數量（error_cases.csv）", "", cnt.to_markdown()]
    (out / "metrics_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
