"""
build_manifest.py - build the pilot / formal test manifest and the image versions.
(Work plan: 資料來源與 Pilot、正式清單、原圖及對照版本)

Design
  * Split first, sample second, so the formal test list is independent of the pilot:
      140k : valid -> dev,  test -> test,  train -> never used (SyntheticSight training data)
      DFF  : 50/50 by person id (hash with the seed); a person never appears in both splits
    --stage pilot  samples from dev,  --stage formal  samples from test.
  * DFF is sampled as matched triplets: the same IMDB-WIKI photo key in wiki (real),
    text2img and inpainting (fake). If any member fails a check, the whole triplet is
    dropped and replaced, so the real and fake DFF groups stay matched.
  * Three versions of every image:
      path_orig    original file in data/raw (never modified)
      path         main "consistent" version: 256x256 RGB PNG; 140k kept as is (already
                   FFHQ-aligned), DFF cropped to the FFHQ face framing with one Lanczos resize
      path_jpeg90  the consistent version re-saved as JPEG q=90 (uniform-compression control)

Run from group20:
    python scripts/build_manifest.py --stage pilot           # ~600 images
    python scripts/build_manifest.py --stage formal          # default 500 per group
    python scripts/build_manifest.py --stage formal --count ffhq=300 stylegan=300 dff=400

Outputs
    data/manifest/manifest_<stage>.csv, rejects_<stage>.csv, run_<stage>.json
    data/manifest/<stage>/proc/*.png, data/manifest/<stage>/jpeg90/*.jpg
    results/YUZI/overlap_audit.csv
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from datalib import (ROOT, SUBSETS, DEFAULT_FRAMING, Landmarker, assign_split,  # noqa: E402
                     collect_pool, crop_to_reference, image_facts, phash, rel)

MAN = ROOT / "data" / "manifest"
RES = ROOT / "results" / "YUZI"
DEFAULT_COUNTS = {"pilot": dict(ffhq=100, stylegan=200, dff=100),
                  "formal": dict(ffhq=500, stylegan=500, dff=500)}
DFF_SUBSETS = ["wiki", "text2img", "inpainting"]


def sha(s, n=10):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def load_framing():
    p = ROOT / "data" / "processed" / "framing_reference.json"
    if p.exists():
        ref = json.loads(p.read_text())
        return {k: ref[k] for k in DEFAULT_FRAMING}, rel(p)
    return dict(DEFAULT_FRAMING), "built-in (earlier 140k FFHQ median)"


class Builder:
    def __init__(self, args, stage_dir, ref):
        self.a, self.ref = args, ref
        self.proc_dir, self.jpg_dir = stage_dir / "proc", stage_dir / "jpeg90"
        self.proc_dir.mkdir(parents=True, exist_ok=True)
        self.jpg_dir.mkdir(parents=True, exist_ok=True)
        self.lmk = None
        self.hashes = []            # (phash, group_key) of accepted images
        self.rejects = []
        # optional hand-made exclusions: data/manifest/manual_exclude.csv  (sample_id,reason)
        mx = MAN / "manual_exclude.csv"
        self.manual = (dict(pd.read_csv(mx).astype(str)[["sample_id", "reason"]].values)
                       if mx.exists() else {})
        if self.manual:
            print(f"manual_exclude.csv: {len(self.manual)} sample_ids excluded")

    def landmarker(self):
        if self.lmk is None:
            self.lmk = Landmarker(stub=self.a.stub_landmarks)
        return self.lmk

    def reject(self, item, subset, reason):
        self.rejects.append(dict(subset=subset, path_orig=rel(item["path"]), reason=reason))
        return None

    def process(self, subset, item, group_key):
        """Return (row, proc_img, hash) or None. Nothing is written yet."""
        sid = f"{subset}_{sha(rel(item['path']))}"
        if sid in self.manual:
            return self.reject(item, subset, f"manual exclusion: {self.manual[sid]}")
        facts = image_facts(item["path"])
        if facts["is_gray"] and not self.a.keep_gray:
            return self.reject(item, subset, "greyscale")
        img = Image.open(item["path"]).convert("RGB")
        extra = dict(framing="original", face_side_px=None, upscale=1.0, oob_frac=0.0,
                     shift_frac=0.0, shrink=1.0, n_faces=None)
        if subset in DFF_SUBSETS:
            lm, n_faces = self.landmarker()(img)
            if lm is None:
                return self.reject(item, subset, "no face detected")
            img, info = crop_to_reference(img, lm, self.ref)
            if info["face_side_px"] < self.a.min_face:
                return self.reject(item, subset, f"face too small (< {self.a.min_face:.0f}px)")
            if info["shift_frac"] > self.a.max_shift or info["shrink"] < self.a.min_shrink:
                return self.reject(item, subset, "face too close to the photo edge")
            extra = dict(framing="matched", **info, n_faces=n_faces)
        elif img.size != (256, 256):
            img = img.resize((256, 256), Image.LANCZOS)
            extra["framing"] = "resized"
        h = phash(item["path"])
        for h2, k2 in self.hashes:
            if k2 != group_key and (h - h2) <= self.a.dup_thresh:
                return self.reject(item, subset, "near-duplicate of an accepted image")
        meta = SUBSETS[subset]
        row = dict(sample_id=sid, path=rel(self.proc_dir / f"{sid}.png"), label=meta["label"],
                   source=meta["source"], split=item["split"], generator=meta["generator"],
                   subset=subset, gen_family=meta["gen_family"], comparison=meta["comparison"],
                   real_source=meta["real_source"],
                   pair_id=f"dff_{sha(item['pair_key'])}" if subset in DFF_SUBSETS else "",
                   identity_key=item["identity_key"], native_split=item["native_split"],
                   path_orig=rel(item["path"]), path_jpeg90=rel(self.jpg_dir / f"{sid}.jpg"),
                   **extra, **facts, phash=str(h))
        return row, img, (h, group_key)

    def commit(self, results):
        rows = []
        for row, img, hk in results:
            img.save(ROOT / row["path"])
            img.save(ROOT / row["path_jpeg90"], quality=self.a.jpeg_quality, subsampling=0)
            self.hashes.append(hk)
            rows.append(row)
        return rows


def overlap_audit():
    rows = [
        ("140k train", "SyntheticSight", "training data", "excluded", "never sampled"),
        ("140k valid", "SyntheticSight", "checkpoint / threshold selection", "dev only", "pilot and threshold work only, not formal test"),
        ("140k test", "SyntheticSight", "held-out test split of its training repo", "usable", "formal test source; WEI to confirm image-level overlap"),
        ("140k (all)", "CNNDetection", "trained on ProGAN + LSUN (20 classes)", "no known overlap", ""),
        ("140k (all)", "UnivFD", "linear head trained on ProGAN + LSUN; CLIP backbone pretrained on web-scale images", "unverifiable (CLIP)", "CLIP pretraining data not public"),
        ("DFF (all)", "CNNDetection", "ProGAN + LSUN", "no known overlap", ""),
        ("DFF (all)", "SyntheticSight", "140k (FFHQ + StyleGAN)", "no known overlap", ""),
        ("DFF (all)", "UnivFD", "ProGAN + LSUN; CLIP web-scale pretraining", "unverifiable (CLIP)", "IMDB-WIKI photos are public web images of celebrities"),
        ("DFF fakes", "(generator) SD 1.5", "trained on LAION web images", "note", "not detector overlap; generator may have seen similar celebrity photos"),
    ]
    df = pd.DataFrame(rows, columns=["data", "model", "model_training_source", "status", "note"])
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "overlap_audit.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["pilot", "formal"], required=True)
    ap.add_argument("--count", nargs="*", default=[], metavar="GROUP=N",
                    help="ffhq=N stylegan=N dff=N (dff = number of matched triplets)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-face", type=float, default=100, help="min face crop side in original pixels")
    ap.add_argument("--max-shift", type=float, default=0.10,
                    help="max shift of the crop box (fraction of its side) needed to stay inside the photo")
    ap.add_argument("--min-shrink", type=float, default=0.90,
                    help="min ratio of used crop side to ideal side (photo smaller than ideal box)")
    ap.add_argument("--keep-gray", action="store_true", help="keep greyscale photos (default: drop)")
    ap.add_argument("--dup-thresh", type=int, default=5)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--stub-landmarks", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    counts = dict(DEFAULT_COUNTS[args.stage])
    for kv in args.count:
        k, v = kv.split("=")
        counts[k] = int(v)
    want_split = "dev" if args.stage == "pilot" else "test"
    t0 = time.time()
    ref, ref_src = load_framing()
    stage_dir = MAN / args.stage
    if stage_dir.exists():                       # remove images from an earlier run of this stage
        import shutil
        shutil.rmtree(stage_dir)
    b = Builder(args, stage_dir, ref)
    rng = random.Random(f"{args.seed}:{args.stage}")
    rows = []

    # ---- 140k: independent sampling
    for subset in ["ffhq", "stylegan"]:
        pool = [dict(p, split=assign_split(subset, p, args.seed)) for p in collect_pool(subset)]
        pool = [p for p in pool if p["split"] == want_split]
        if not pool:
            print(f"[{subset}] no {want_split} files found - skipped")
            continue
        rng.shuffle(pool)
        got = 0
        for item in tqdm(pool, desc=subset, total=counts[subset]):
            if got >= counts[subset]:
                break
            r = b.process(subset, item, group_key=f"140k:{item['identity_key']}")
            if r:
                rows += b.commit([r])
                got += 1

    # ---- DFF: matched triplets by pair key
    pools = {s: {p["pair_key"]: dict(p, split=assign_split(s, p, args.seed)) for p in collect_pool(s)}
             for s in DFF_SUBSETS}
    present = [s for s in DFF_SUBSETS if pools[s]]
    if present:
        keys = set.intersection(*(set(pools[s]) for s in present))
        keys = sorted(k for k in keys if pools[present[0]][k]["split"] == want_split)
        rng.shuffle(keys)
        print(f"DFF: {len(keys)} {want_split} keys present in all of {present}")
        got = 0
        for key in tqdm(keys, desc="dff triplets", total=counts["dff"]):
            if got >= counts["dff"]:
                break
            res = []
            for s in present:
                r = b.process(s, pools[s][key], group_key=f"dff:{key}")
                if r is None:
                    break
                res.append(r)
            if len(res) == len(present):
                rows += b.commit(res)
                got += 1
            elif res:
                b.rejects.append(dict(subset="dff", path_orig=key, reason="triplet dropped (a member failed)"))
    else:
        print("DFF: no data under data/raw/dff - run scripts/dff_download.py first")

    man = pd.DataFrame(rows)
    man.insert(len(man.columns), "seed", args.seed)
    man.insert(len(man.columns), "stage", args.stage)
    MAN.mkdir(parents=True, exist_ok=True)
    man.to_csv(MAN / f"manifest_{args.stage}.csv", index=False)
    rej = pd.DataFrame(b.rejects, columns=["subset", "path_orig", "reason"])
    rej.to_csv(MAN / f"rejects_{args.stage}.csv", index=False)
    (MAN / f"run_{args.stage}.json").write_text(json.dumps(dict(
        vars(args), counts=counts, split_sampled=want_split, framing_reference=ref,
        framing_source=ref_src, n_rows=len(man), runtime_min=round((time.time() - t0) / 60, 1)), indent=2))
    overlap_audit()

    print(f"\nmanifest_{args.stage}.csv: {len(man)} images")
    if len(man):
        print(man.groupby(["comparison", "subset", "label"]).size().to_string())
        print("\nRejects by reason:\n", rej.reason.value_counts().to_string() if len(rej) else " none")
        if (man.framing == "matched").any():
            d = man[man.framing == "matched"]
            print(f"\nDFF crops: upscale median {d.upscale.median():.2f} (max {d.upscale.max():.2f}), "
                  f"shifted (>1%) {100 * (d.shift_frac > 0.01).mean():.0f}%, shrunk {100 * (d.shrink < 0.999).mean():.0f}%")
        print("\nColourfulness by subset (B&W ~0; dropped if < 5 unless --keep-gray):")
        print(man.groupby("subset").colorfulness.describe(percentiles=[.1, .5])[["min", "10%", "50%"]].round(1).to_string())
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Next: python scripts/check_manifest.py --stage {args.stage}")


if __name__ == "__main__":
    main()
