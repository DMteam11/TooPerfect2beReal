"""
data_audit.py - format / source audit of the RAW data, before any processing.
(Work plan: 附圖問題 | 真／假資料的格式與來源差異)

For each subset (ffhq, stylegan, wiki, text2img, inpainting) a random sample of
original files is inspected: format, colour mode, resolution, aspect ratio,
JPEG quality, chroma subsampling, EXIF / ICC, file size, bits per pixel, greyscale.

    python scripts/data_audit.py                 # 500 files per subset
    python scripts/data_audit.py --n 2000

Outputs (results/YUZI/):
    pool_counts.csv            how many files each subset has, per native split
    format_audit_images.csv    one row per inspected file
    format_audit_summary.csv   one row per subset (the audit table)
    format_audit_summary.md    same table, readable, with automatic warnings
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from datalib import ROOT, SUBSETS, collect_pool, image_facts, rel  # noqa: E402

OUT = ROOT / "results" / "YUZI"


def pct(s):
    return round(100 * s.mean(), 1)


def summarise(df):
    rows = []
    for sub, g in df.groupby("subset", sort=False):
        fmt = g.orig_format.value_counts(normalize=True).mul(100).round(1)
        jq = g.jpeg_q_est.dropna()
        ss = g.jpeg_subsampling[g.jpeg_subsampling != ""].value_counts(normalize=True).mul(100).round(1)
        rows.append({
            "subset": sub, "label": SUBSETS[sub]["label"], "generator": SUBSETS[sub]["generator"],
            "n_inspected": len(g),
            "formats_%": "; ".join(f"{k} {v}" for k, v in fmt.items()),
            "modes": "; ".join(f"{k} {v}" for k, v in g.orig_mode.value_counts().items()),
            "width_median": int(g.orig_w.median()), "width_min": int(g.orig_w.min()), "width_max": int(g.orig_w.max()),
            "height_median": int(g.orig_h.median()),
            "square_%": pct((g.aspect - 1).abs() < 0.01),
            "jpeg_q_median": jq.median() if len(jq) else None,
            "jpeg_q_p10_p90": f"{jq.quantile(.1):.0f}-{jq.quantile(.9):.0f}" if len(jq) else "",
            "subsampling_%": "; ".join(f"{k} {v}" for k, v in ss.items()),
            "colorfulness_median": round(g.colorfulness.median(), 1), "gray_%": pct(g.is_gray), "exif_%": pct(g.has_exif), "icc_%": pct(g.has_icc),
            "file_kb_median": g.file_kb.median(), "bpp_median": g.bits_per_pixel.median(),
        })
    return pd.DataFrame(rows)


def num(series):
    return {k: round(float(v), 1) for k, v in series.items()}


def warnings(summ):
    """Flag differences a detector could exploit instead of real/fake evidence."""
    w = []
    for comp, subs in [("GAN", ["ffhq", "stylegan"]), ("DFF", ["wiki", "text2img", "inpainting"])]:
        s = summ[summ.subset.isin(subs)].set_index("subset")
        if len(s) < 2:
            continue
        if s["formats_%"].nunique() > 1:
            w.append(f"[{comp}] file formats differ between groups: " + " | ".join(f"{k}: {v}" for k, v in s["formats_%"].items()))
        if s.width_median.max() > 1.5 * s.width_median.min():
            w.append(f"[{comp}] resolution differs (median width {num(s.width_median)})")
        if (s["square_%"].max() - s["square_%"].min()) > 20:
            w.append(f"[{comp}] aspect ratio differs (square % {num(s['square_%'])})")
        if (s["gray_%"].max() - s["gray_%"].min()) > 2:
            w.append(f"[{comp}] greyscale share differs (gray % {num(s['gray_%'])})")
        if (s["exif_%"].max() - s["exif_%"].min()) > 20:
            w.append(f"[{comp}] EXIF metadata differs (exif % {num(s['exif_%'])})")
        jq = s.jpeg_q_median.dropna()
        if len(jq) > 1 and jq.max() - jq.min() >= 5:
            w.append(f"[{comp}] JPEG quality differs (median {num(jq)})")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="files inspected per subset")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    counts, rows = [], []
    for sub in SUBSETS:
        pool = collect_pool(sub)
        if not pool:
            print(f"[{sub}] no files found - skipped")
            continue
        for split, k in pd.Series([p["native_split"] for p in pool]).value_counts().items():
            counts.append(dict(subset=sub, native_split=split, n_files=k))
        usable = [p for p in pool if p["native_split"] != "train"]     # 140k train is never used
        for item in tqdm(rng.sample(usable, min(args.n, len(usable))), desc=sub):
            try:
                rows.append(dict(subset=sub, path=rel(item["path"]), **image_facts(item["path"])))
            except Exception as e:                                         # unreadable file
                rows.append(dict(subset=sub, path=rel(item["path"]), orig_format=f"ERROR: {e}"))

    pd.DataFrame(counts).to_csv(OUT / "pool_counts.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "format_audit_images.csv", index=False)
    bad = df.orig_format.astype(str).str.startswith("ERROR")
    summ = summarise(df[~bad])
    summ.to_csv(OUT / "format_audit_summary.csv", index=False)

    warn = warnings(summ)
    md = ["# Format audit (raw files)", "",
          f"seed {args.seed}, up to {args.n} files per subset; 140k train split not inspected.", "",
          summ.to_markdown(index=False), "", "## Automatic warnings", ""]
    md += [f"- {x}" for x in warn] or ["- none"]
    md += ["", f"Unreadable files: {int(bad.sum())}"]
    (OUT / "format_audit_summary.md").write_text("\n".join(md), encoding="utf-8")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n", pd.DataFrame(counts).pivot(index="subset", columns="native_split", values="n_files").fillna(0).astype(int))
        print("\n", summ.drop(columns=["modes"]).to_string(index=False))
    print("\nWarnings:")
    for x in warn or ["none"]:
        print(" -", x)
    print(f"\nSaved to {rel(OUT)}")


if __name__ == "__main__":
    main()
