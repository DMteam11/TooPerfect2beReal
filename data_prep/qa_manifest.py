"""
qa_manifest.py - contact sheets to eyeball a manifest.

    python scripts/qa_manifest.py --stage pilot

Writes results/YUZI/qa_<stage>_<subset>.png (5x5 random images per subset) and
results/YUZI/qa_<stage>_dff_triplets.png (8 DFF pairs: wiki | text2img | inpainting
side by side, to check that the three versions really belong together).
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from check_manifest import load_manifest, image_path  # noqa: E402
from datalib import ROOT, rel  # noqa: E402

OUT = ROOT / "results" / "YUZI"
T = 160


def sheet(paths, cols, labels=None):
    rows = (len(paths) + cols - 1) // cols
    g = Image.new("RGB", (cols * T, rows * T), "white")
    d = ImageDraw.Draw(g)
    for k, p in enumerate(paths):
        x, y = (k % cols) * T, (k // cols) * T
        g.paste(Image.open(p).convert("RGB").resize((T, T)), (x, y))
        if labels:
            d.rectangle([x, y, x + T, y + 14], fill="black")
            d.text((x + 3, y + 1), labels[k], fill="white")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--version", default="proc", choices=["proc", "jpeg90", "orig"])
    ap.add_argument("--review", metavar="SUBSET",
                    help="show EVERY image of one subset with its sample_id (for manual_exclude.csv)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = load_manifest(args.stage)

    if args.review:
        g = man[man.subset == args.review].sort_values("sample_id").reset_index(drop=True)
        for k in range(0, len(g), 50):                   # 50 per page (10 x 5)
            part = g.iloc[k:k + 50]
            out = OUT / f"review_{args.stage}_{args.review}_{k // 50 + 1}.png"
            sheet([image_path(r, args.version) for _, r in part.iterrows()], 10,
                  [r.sample_id.split("_")[-1] for _, r in part.iterrows()]).save(out)
            print("wrote", rel(out))
        print("Write the IDs to exclude in data/manifest/manual_exclude.csv as\n"
              f"sample_id,reason\n{args.review}_<id>,non-photographic (illustration)")
        return

    for subset, g in man.groupby("subset"):
        s = g.sample(min(25, len(g)), random_state=0)
        out = OUT / f"qa_{args.stage}_{subset}.png"
        sheet([image_path(r, args.version) for _, r in s.iterrows()], 5).save(out)
        print("wrote", rel(out))

    dff = man[man.comparison == "DFF"]
    if len(dff):
        order = {"wiki": 0, "text2img": 1, "inpainting": 2}
        pids = dff.pair_id.drop_duplicates().sample(min(8, dff.pair_id.nunique()), random_state=0)
        paths, labels = [], []
        for pid in pids:
            trip = dff[dff.pair_id == pid].sort_values("subset", key=lambda s: s.map(order))
            for _, r in trip.iterrows():
                paths.append(image_path(r, args.version))
                labels.append(f"{r.subset} up{r.upscale:.1f}")
        out = OUT / f"qa_{args.stage}_dff_triplets.png"
        sheet(paths, 3, labels).save(out)
        print("wrote", rel(out))


if __name__ == "__main__":
    main()
