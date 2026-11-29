"""
dff_download.py - download DeepFakeFace (DFF) subsets from Hugging Face and unzip them.

    pip install huggingface_hub
    python scripts/dff_download.py                       # wiki + text2img + inpainting
    python scripts/dff_download.py --subsets wiki        # one subset only
    python scripts/dff_download.py --list                # just list the files in the repo

Result:  data/raw/dff/<subset>/...   (zips kept in data/raw/dff/_zips; delete later to save space)
Dataset: https://huggingface.co/datasets/OpenRL/DeepFakeFace  (Apache-2.0)
"""
import argparse
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from datalib import RAW_DFF, IMG_EXT, rel  # noqa: E402

REPO = "OpenRL/DeepFakeFace"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["wiki", "text2img", "inpainting"])
    ap.add_argument("--list", action="store_true", help="only list repo files")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    print("Files in repo:", files)
    if args.list:
        return

    zips_dir = RAW_DFF / "_zips"
    zips_dir.mkdir(parents=True, exist_ok=True)
    for subset in args.subsets:
        cand = [f for f in files if f.lower().endswith(".zip") and Path(f).stem.lower() == subset]
        if not cand:
            print(f"[{subset}] no '{subset}.zip' in repo - skipped. Check the file list above.")
            continue
        print(f"\n[{subset}] downloading {cand[0]} ...")
        zp = Path(hf_hub_download(REPO, cand[0], repo_type="dataset", local_dir=zips_dir))
        out = RAW_DFF / subset
        if out.exists() and any(out.rglob("*")):
            print(f"[{subset}] {rel(out)} already has files - not re-extracting")
        else:
            print(f"[{subset}] extracting to {rel(out)} ...")
            with zipfile.ZipFile(zp) as z:
                z.extractall(out)

        imgs = [p for p in out.rglob("*") if p.suffix.lower() in IMG_EXT]
        exts = Counter(p.suffix.lower() for p in imgs)
        print(f"[{subset}] {len(imgs)} images, extensions: {dict(exts)}")
        for p in imgs[:3]:
            print("   e.g.", rel(p))


if __name__ == "__main__":
    main()
