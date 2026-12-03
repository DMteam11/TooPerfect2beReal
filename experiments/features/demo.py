"""Render the RGB image and ROI masks side by side for visual review."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_erosion

from experiments.features.skin import SkinROI


SIZE = 208
LABEL_HEIGHT = 22
GAP = 6
COLORS = {
    "background": (145, 0, 190),
    "skin": (0, 121, 234),
    "cheeks": (255, 199, 0),
    "eyes": (242, 37, 42),
    "mouth": (0, 179, 71),
    "forehead": (0, 231, 211),
}


def render_tile(rgb: np.ndarray, roi: SkinROI, forehead: np.ndarray, metrics: dict) -> Image.Image:
    annotated = rgb.copy()
    mask_image = rgb.copy()
    status = "OK"
    if roi.landmarks is None:
        mask_image[:] = (36, 36, 36)
        status = roi.failure_reason or "ROI failed"
    else:
        annotated[forehead & ~binary_erosion(forehead, iterations=2)] = COLORS["forehead"]
        for name, color in COLORS.items():
            mask = forehead if name == "forehead" else roi.masks[name]
            mask_image[mask] = color
        if metrics["forehead_laplacian_variance"] is None:
            status = "insufficient forehead skin"
        elif metrics["forehead_visible_fraction"] is not None:
            status = f"{metrics['forehead_visible_fraction']:.0%} forehead skin"

    original = Image.fromarray(annotated)
    if roi.landmarks is not None:
        dots = ImageDraw.Draw(original)
        for x, y in roi.landmarks:
            dots.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 241, 44))

    tile = Image.new("RGB", (2 * SIZE + GAP, SIZE + LABEL_HEIGHT), "white")
    draw = ImageDraw.Draw(tile)
    draw.text((2, 4), f"{roi.sample_id} [{status}]", fill="#172331", font=ImageFont.load_default(size=13))
    tile.paste(ImageOps.pad(original, (SIZE, SIZE)), (0, LABEL_HEIGHT))
    tile.paste(
        ImageOps.pad(Image.fromarray(mask_image), (SIZE, SIZE), method=Image.Resampling.NEAREST),
        (SIZE + GAP, LABEL_HEIGHT),
    )
    return tile


def save_grid(tiles: list[Image.Image], path) -> None:
    columns = min(5, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    tile_width, tile_height = tiles[0].size
    header_height = 60
    canvas = Image.new("RGB", (columns * (tile_width + GAP), header_height + rows * tile_height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "Skin ROI demo | Landmarks (left), masks (right)", fill="#172331",
              font=ImageFont.load_default(size=17))
    font = ImageFont.load_default(size=12)
    x = 4
    for name in ("forehead", "cheeks", "skin", "eyes", "mouth", "background"):
        draw.rectangle((x, 32, x + 12, 44), fill=COLORS[name])
        draw.text((x + 16, 31), name, fill="#172331", font=font)
        x += 29 + round(font.getlength(name))
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        canvas.paste(tile, (column * (tile_width + GAP), header_height + row * tile_height))
    canvas.save(path)
