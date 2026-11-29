"""
export_manifest.py - convert YUZI's manifests to the team format (INTERFACE_CONTRACT.md §1)
and copy the images into the team repo.

    python scripts/export_manifest.py --repo ..\\TooPerfect2beReal            # smoke + pilot + formal
    python scripts/export_manifest.py --repo ..\\TooPerfect2beReal --stages smoke

Writes, inside the repo:
    data/smoke_manifest.csv   (split = pilot, 10 images, for --check-interface)
    data/pilot_manifest.csv   (split = pilot)
    data/test_manifest.csv    (split = test, the fixed formal test list)
    data/images/<stage>/proc/<sample_id>.png     main version   (column `path`)
    data/images/<stage>/jpeg90/<sample_id>.jpg   control version (column `path_jpeg90`)
Paths are relative to the CSV folder (data/), as the contract requires.
Images are NOT for git: data/images/ must be in .gitignore (the script checks).

Contract mapping
    source    : 140k | dff_wiki | dff_text2img | dff_inpainting
    generator : stylegan | sd_text2img | sd_inpainting ; empty for real images
    split     : pilot | test
Extra columns (subset, comparison, pair_id, jpeg_subsampling, upscale, ...) are kept;
data.manifest.load_manifest ignores them.
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from datalib import ROOT  # noqa: E402

SRC = ROOT / "data" / "manifest"
STAGES = {"smoke": ("smoke", "pilot"), "pilot": ("pilot", "pilot"), "formal": ("test", "test")}
SOURCE = {"ffhq": "140k", "stylegan": "140k", "wiki": "dff_wiki",
          "text2img": "dff_text2img", "inpainting": "dff_inpainting"}
GENERATOR = {"ffhq": "", "wiki": "", "stylegan": "stylegan",
             "text2img": "sd_text2img", "inpainting": "sd_inpainting"}
FIRST = ["sample_id", "path", "label", "source", "split", "generator"]
DROP = ["path", "path_jpeg90", "source", "split", "generator", "stage"]


def export(stage, repo, copy):
    name, split = STAGES[stage]
    man = pd.read_csv(SRC / f"manifest_{stage}.csv", dtype=str, keep_default_na=False)
    data_dir = repo / "data"
    img_dir = data_dir / "images" / name
    out = pd.DataFrame({
        "sample_id": man.sample_id,
        "path": [f"images/{name}/proc/{s}.png" for s in man.sample_id],
        "label": man.label,
        "source": man.subset.map(SOURCE),
        "split": split,
        "generator": man.subset.map(GENERATOR),
    })
    out["path_jpeg90"] = [f"images/{name}/jpeg90/{s}.jpg" for s in man.sample_id]
    extra = man.drop(columns=[c for c in DROP if c in man.columns])
    extra = extra.drop(columns=["sample_id", "label"])
    out = pd.concat([out, extra.reset_index(drop=True)], axis=1)
    out = out.rename(columns={"generator_orig": "generator_detail"})

    if copy:
        for sub in ("proc", "jpeg90"):
            (img_dir / sub).mkdir(parents=True, exist_ok=True)
        for (_, r), dst in tqdm(zip(man.iterrows(), out.path), total=len(man), desc=f"copy {name}"):
            shutil.copy2(ROOT / r.path, data_dir / dst)
            shutil.copy2(ROOT / r.path_jpeg90, data_dir / f"images/{name}/jpeg90/{r.sample_id}.jpg")

    csv_path = data_dir / f"{name}_manifest.csv"
    out.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path, split


def validate(repo, csv_path, split):
    """Read the CSV back with the team's own loader (strict generator rules)."""
    sys.path.insert(0, str(repo))
    try:
        from data.manifest import load_manifest
    finally:
        sys.path.pop(0)
    samples = load_manifest(csv_path, split=split, require_generator=True)
    n_fake = sum(s.label for s in samples)
    return len(samples), n_fake


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the TooPerfect2beReal clone")
    ap.add_argument("--stages", nargs="+", default=["smoke", "pilot", "formal"], choices=list(STAGES))
    ap.add_argument("--no-copy", action="store_true", help="write CSVs only (images already copied)")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / "data" / "manifest.py").exists():
        sys.exit(f"{repo} does not look like the TooPerfect2beReal repo (no data/manifest.py)")

    gi = (repo / ".gitignore").read_text(encoding="utf-8") if (repo / ".gitignore").exists() else ""
    if "/data/images/" not in gi:
        with open(repo / ".gitignore", "a", encoding="utf-8") as f:
            f.write("\n# YUZI data prep: images are shared outside git\n/data/images/\n")
        print("added /data/images/ to .gitignore")

    for stage in args.stages:
        if not (SRC / f"manifest_{stage}.csv").exists():
            print(f"[{stage}] manifest_{stage}.csv not found - skipped")
            continue
        csv_path, split = export(stage, repo, copy=not args.no_copy)
        n, n_fake = validate(repo, csv_path, split)
        print(f"[{stage}] {csv_path.relative_to(repo).as_posix()}: {n} images "
              f"({n - n_fake} real, {n_fake} fake) - passes data.manifest.load_manifest(require_generator=True)")


if __name__ == "__main__":
    main()
