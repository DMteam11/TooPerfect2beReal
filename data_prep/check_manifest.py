"""
check_manifest.py - validate a manifest and (optionally) write the small hand-off list for DA.
(Work plan: 正式清單與共用入口 - 小清單、正式欄位與讀圖測例)

    python scripts/check_manifest.py --stage pilot
    python scripts/check_manifest.py --stage pilot --make-smoke 2     # 2 images per subset -> manifest_smoke.csv

Also importable from DA's project code:
    from check_manifest import load_manifest, image_path
    man = load_manifest("pilot")                     # pandas DataFrame
    p = image_path(man.iloc[0], version="proc")      # "proc" | "jpeg90" | "orig"
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from datalib import ROOT  # noqa: E402

MAN = ROOT / "data" / "manifest"
REQUIRED = ["sample_id", "path", "label", "source", "split", "generator"]
EXTRA = ["subset", "gen_family", "comparison", "pair_id", "identity_key",
         "path_orig", "path_jpeg90", "framing", "seed", "stage"]
VERSION_COL = {"proc": "path", "jpeg90": "path_jpeg90", "orig": "path_orig"}


def load_manifest(stage):
    return pd.read_csv(MAN / f"manifest_{stage}.csv", dtype={"pair_id": str}, keep_default_na=False)


def image_path(row, version="proc"):
    return ROOT / row[VERSION_COL[version]]


def check(man, stage):
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    missing = [c for c in REQUIRED + EXTRA if c not in man.columns]
    ok("required + extra columns present", not missing, f"missing: {missing}" if missing else "")
    ok("sample_id unique", man.sample_id.is_unique, f"{man.sample_id.duplicated().sum()} duplicates")
    ok("label is 0/1", man.label.isin([0, 1]).all())
    ok("one split per manifest", man.split.nunique() == 1, str(man.split.unique()))

    # every comparison group needs real AND fake (AUC is undefined otherwise)
    lab = man.groupby("comparison").label.nunique()
    ok("each comparison has real and fake", (lab == 2).all(), lab.to_dict())

    # DFF triplets complete
    dff = man[man.comparison == "DFF"]
    if len(dff):
        sizes = dff.groupby("pair_id").size()
        ok("DFF triplets complete", sizes.nunique() == 1, f"group sizes {sizes.value_counts().to_dict()}")

    # files exist and read as 256x256 RGB
    bad = []
    for _, r in man.iterrows():
        for v in ("proc", "jpeg90", "orig"):
            p = image_path(r, v)
            if not p.exists():
                bad.append(f"{r.sample_id}:{v} missing")
                continue
            if v != "orig":
                with Image.open(p) as im:
                    if im.size != (256, 256) or im.mode != "RGB":
                        bad.append(f"{r.sample_id}:{v} {im.size} {im.mode}")
    ok("all files exist; proc/jpeg90 are 256x256 RGB", not bad, "; ".join(bad[:5]))

    # identity leakage against the other stage (pilot=dev vs formal=test)
    other = {"pilot": "formal", "formal": "pilot"}.get(stage)
    if other and (MAN / f"manifest_{other}.csv").exists():
        o = load_manifest(other)
        shared_id = set(man.identity_key) & set(o.identity_key)
        shared_file = set(man.path_orig) & set(o.path_orig)
        ok(f"no person / file shared with {other}", not shared_id and not shared_file,
           f"{len(shared_id)} identities, {len(shared_file)} files shared")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "formal", "smoke"], required=True)
    ap.add_argument("--make-smoke", type=int, default=0, metavar="N",
                    help="write manifest_smoke.csv with N images per subset for DA's run.py test")
    args = ap.parse_args()

    man = load_manifest(args.stage)
    print(f"manifest_{args.stage}.csv: {len(man)} rows\n")
    print(man.groupby(["comparison", "subset", "label"]).size().to_string(), "\n")
    res = check(man, args.stage)
    for name, passed, detail in res:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not passed else ""))
    print("\nALL CHECKS PASSED" if all(p for _, p, _ in res) else "\nSOME CHECKS FAILED")

    if args.make_smoke:
        n = args.make_smoke
        parts = [g.sample(min(len(g), n), random_state=0)
                 for s, g in man[man.comparison != "DFF"].groupby("subset")]
        dff = man[man.comparison == "DFF"]
        if len(dff):                                   # keep DFF triplets whole
            pids = pd.Series(dff.pair_id.unique()).sample(min(n, dff.pair_id.nunique()), random_state=0)
            parts.append(dff[dff.pair_id.isin(pids)])
        smoke = pd.concat(parts).assign(stage="smoke")
        smoke.to_csv(MAN / "manifest_smoke.csv", index=False)
        print(f"\nWrote data/manifest/manifest_smoke.csv ({len(smoke)} rows) for DA")


if __name__ == "__main__":
    main()
