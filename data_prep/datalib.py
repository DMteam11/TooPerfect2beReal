"""
datalib.py - shared helpers for YUZI Phase 1 (Data Preparation).

Sources (subsets) handled here
  140k  : ffhq (real), stylegan (fake, GAN)          data/raw/140k/.../{train,valid,test}/{real,fake}
  DFF   : wiki (real, IMDB-WIKI), text2img (fake, SD 1.5), inpainting (fake, SD 1.5 inpainting)
                                                      data/raw/dff/{wiki,text2img,inpainting}/...
All paths written to CSV are relative to the group20 folder with forward slashes,
so the same files work on Windows, macOS and Colab.
"""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

# working folder that holds data/raw, data/manifest, results/YUZI.
# Default: the folder above scripts/ (group20). In the team repo set TP2R_WORK to that folder.
ROOT = Path(os.environ.get("TP2R_WORK", Path(__file__).resolve().parents[1])).resolve()
RAW = ROOT / "data" / "raw"
RAW_140K = RAW / "140k"
RAW_DFF = RAW / "dff"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# subset -> fixed descriptors (one row per group in every table)
SUBSETS = {
    "ffhq":       dict(source="140k", label=0, generator="none",             gen_family="real",      real_source="FFHQ",      comparison="GAN"),
    "stylegan":   dict(source="140k", label=1, generator="StyleGAN",         gen_family="GAN",       real_source="",          comparison="GAN"),
    "wiki":       dict(source="DFF",  label=0, generator="none",             gen_family="real",      real_source="IMDB-WIKI", comparison="DFF"),
    "text2img":   dict(source="DFF",  label=1, generator="SD1.5-text2img",   gen_family="diffusion", real_source="",          comparison="DFF"),
    "inpainting": dict(source="DFF",  label=1, generator="SD1.5-inpainting", gen_family="diffusion", real_source="",          comparison="DFF"),
}

# 68-point landmark groups
LEFT_EYE, RIGHT_EYE, MOUTH = list(range(36, 42)), list(range(42, 48)), list(range(48, 68))

# FFHQ framing measured in the earlier 140k run (median of 500 real faces);
# used if data/processed/framing_reference.json is not present
DEFAULT_FRAMING = {"eye_mid_x": 0.497, "eye_mid_y": 0.469, "eye_mouth_dist": 0.272}

STD_LUMA_Q = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def rel(p) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


# ------------------------------------------------------------ pools
def _find_140k_split(split):
    for p in RAW_140K.rglob(split):
        if (p / "real").is_dir() and (p / "fake").is_dir():
            return p
    return None


def _dff_root(subset):
    """data/raw/dff/<subset>; if the zip added an extra <subset>/ level, step into it."""
    r = RAW_DFF / subset
    if not r.is_dir():
        return None
    while True:
        kids = [k for k in r.iterdir() if not k.name.startswith(".")]
        if len(kids) == 1 and kids[0].is_dir() and kids[0].name.lower() == subset:
            r = kids[0]
        else:
            return r


def identity_key(subset, stem, parent):
    """IMDB-WIKI file names start with the person id (e.g. 10049200_1891-09-16_1958).
    Use it so one person never ends up in both dev and test."""
    if subset in ("ffhq", "stylegan"):
        return f"{subset}:{stem}"                      # each image its own identity
    m = re.match(r"^(nm)?(\d+)_", stem)
    return f"dff:{m.group(2)}" if m else f"dff:{parent}/{stem}"


def collect_pool(subset):
    """Return list of dicts: path, native_split, pair_key, identity_key."""
    out = []
    if subset in ("ffhq", "stylegan"):
        cls = "real" if subset == "ffhq" else "fake"
        for split in ("train", "valid", "test"):
            d = _find_140k_split(split)
            if d is None:
                continue
            for p in sorted((d / cls).glob("*")):
                if p.suffix.lower() in IMG_EXT:
                    out.append(dict(path=p, native_split=split, pair_key="",
                                    identity_key=identity_key(subset, p.stem, "")))
    else:
        r = _dff_root(subset)
        if r is None:
            return out
        for p in sorted(r.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                key = p.relative_to(r).with_suffix("").as_posix()
                out.append(dict(path=p, native_split="none", pair_key=key,
                                identity_key=identity_key(subset, p.stem, p.parent.name)))
    return out


def assign_split(subset, item, seed):
    """dev / test / excluded.
    140k : valid -> dev, test -> test, train -> excluded (SyntheticSight training data).
    DFF  : no official split -> 50/50 by hash of identity (pairs and the same person stay together)."""
    if subset in ("ffhq", "stylegan"):
        return {"valid": "dev", "test": "test"}.get(item["native_split"], "excluded")
    h = hashlib.sha256(f"{seed}:{item['identity_key']}".encode()).hexdigest()
    return "test" if int(h[:8], 16) % 2 == 0 else "dev"


# ------------------------------------------------------- image facts
def estimate_jpeg_quality(img):
    q = getattr(img, "quantization", None)
    if not q or 0 not in q:
        return None
    t = np.sort(np.array(q[0], dtype=float))
    best, err_best = None, np.inf
    for quality in range(1, 101):
        s = 5000 / quality if quality < 50 else 200 - 2 * quality
        ref = np.sort(np.clip(np.floor((STD_LUMA_Q * s + 50) / 100), 1, 255))
        e = np.abs(ref - t).mean()
        if e < err_best:
            best, err_best = quality, e
    return best


def jpeg_subsampling(img):
    try:
        from PIL import JpegImagePlugin
        return {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(img), "other")
    except Exception:
        return ""


GRAY_CF = 5.0   # Hasler & Suesstrunk colorfulness; ~0 for B&W, typical colour photos 20-80


def colorfulness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def image_facts(path):
    """Format / size / compression facts of the ORIGINAL file (nothing is modified)."""
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        fmt, mode = im.format, im.mode
        q = estimate_jpeg_quality(im) if fmt == "JPEG" else None
        sub = jpeg_subsampling(im) if fmt == "JPEG" else ""
        has_exif = bool(im.info.get("exif"))
        has_icc = bool(im.info.get("icc_profile"))
        # box-average to 32x32 first so pixel noise does not count as colour
        rgb = np.asarray(im.convert("RGB").resize((32, 32), Image.BOX), dtype=np.float64)
    cf = colorfulness(rgb)
    # near-monochrome (incl. slightly tinted B&W): colorfulness below GRAY_CF
    is_gray = mode in ("L", "LA", "1") or cf < GRAY_CF
    size = p.stat().st_size
    return dict(orig_format=fmt, orig_mode=mode, orig_w=w, orig_h=h,
                aspect=round(w / h, 4), megapixels=round(w * h / 1e6, 4),
                file_kb=round(size / 1024, 1), bits_per_pixel=round(size * 8 / (w * h), 3),
                jpeg_q_est=q, jpeg_subsampling=sub, has_exif=has_exif, has_icc=has_icc,
                colorfulness=round(cf, 2), is_gray=bool(is_gray))


# --------------------------------------------------------- landmarks
class Landmarker:
    """face_alignment 68 points on CPU. flip_input=False: flip-averaging would make
    landmarks artificially symmetric."""
    def __init__(self, stub=False):
        self.stub = stub
        if stub:
            return
        import face_alignment
        lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
        kw = dict(device="cpu", flip_input=False, face_detector="sfd")
        try:
            self.fa = face_alignment.FaceAlignment(lt, compile=False, **kw)
        except TypeError:
            self.fa = face_alignment.FaceAlignment(lt, **kw)

    def __call__(self, img):
        """(landmarks of the largest face or None, number of faces)"""
        if self.stub:                                   # testing only
            w, h = img.size
            s = min(w, h) * 0.5
            cx, cy = w / 2, h / 2
            lm = np.tile([cx, cy], (68, 1)).astype(np.float32)
            lm[LEFT_EYE] = [cx - 0.22 * s, cy - 0.1 * s]
            lm[RIGHT_EYE] = [cx + 0.22 * s, cy - 0.1 * s]
            lm[MOUTH] = [cx, cy + 0.42 * s]
            return lm, 1
        # large photos: detect on a copy with max side 800 px (much faster on CPU), then scale back
        scale = min(1.0, 800 / max(img.size))
        det = img if scale == 1.0 else img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.BILINEAR)
        res = self.fa.get_landmarks_from_image(np.asarray(det), return_bboxes=True)
        lms, _, boxes = res if isinstance(res, tuple) else (res, None, None)
        if not lms:
            return None, 0
        lms = [np.asarray(l)[:, :2] / scale for l in lms]
        if boxes is not None:
            boxes = [np.asarray(b[:4]) / scale for b in boxes]
        i = 0
        if boxes is not None and len(boxes) == len(lms):
            i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        return np.asarray(lms[i], dtype=np.float32)[:, :2], len(lms)


def crop_to_reference(img, lm, ref, out_size=256):
    """Square crop so eyes/mouth sit where they sit in FFHQ, then ONE Lanczos resize.
    No rotation and NO padding: if the ideal box leaves the photo, it is shifted back
    inside (and shrunk only if it is larger than the photo), so no black borders appear.
    Returns (image, info) with info = face_side_px (ideal crop side), upscale,
    oob_frac (share of the ideal box outside the photo), shift_frac (how far the box
    had to move, relative to its side) and shrink (crop side actually used / ideal side)."""
    eye = (lm[LEFT_EYE].mean(0) + lm[RIGHT_EYE].mean(0)) / 2
    mouth = lm[MOUTH].mean(0)
    em = float(np.linalg.norm(mouth - eye))
    ideal = em / ref["eye_mouth_dist"]
    x0, y0 = eye[0] - ref["eye_mid_x"] * ideal, eye[1] - ref["eye_mid_y"] * ideal
    w, h = img.size
    inter = max(0, min(x0 + ideal, w) - max(x0, 0)) * max(0, min(y0 + ideal, h) - max(y0, 0))
    oob = 1 - inter / ideal ** 2
    side = min(ideal, w, h)
    cx, cy = x0 + ideal / 2, y0 + ideal / 2               # keep the same centre if shrunk
    nx0 = float(np.clip(cx - side / 2, 0, w - side))
    ny0 = float(np.clip(cy - side / 2, 0, h - side))
    shift = max(abs(nx0 - (cx - side / 2)), abs(ny0 - (cy - side / 2))) / side
    out = img.crop((nx0, ny0, nx0 + side, ny0 + side)).resize((out_size, out_size), Image.LANCZOS)
    return out, dict(face_side_px=round(float(ideal), 1), upscale=round(float(out_size / side), 3),
                     oob_frac=round(float(oob), 4), shift_frac=round(float(shift), 4),
                     shrink=round(float(side / ideal), 4))


def phash(path):
    import imagehash
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB"))
