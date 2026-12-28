"""Shared single-frame analysis for the CLI and the local image viewer."""

import numpy as np
from PIL import Image

from .evaluate import segment
from .measure import measure
from .quality import audit

REGION_FIELDS = ["id", "area_px", "x", "y", "border", "diameter_px", "diameter_um"]


def read_frame(source, *, max_pixels=None):
    with Image.open(source, formats=("PNG", "TIFF", "JPEG") if max_pixels else None) as im:
        if min(im.size) < 16:
            raise ValueError("Both sides must be at least 16 pixels.")
        if max_pixels and (im.width * im.height > max_pixels or max(im.size) > 4096):
            raise ValueError("Choose an image up to 2 megapixels and 4096 pixels per side.")
        if im.mode not in ("L", "RGB", "RGBA"):
            raise ValueError("Supply an 8-bit grayscale or RGB image.")
        return np.asarray(im.convert("L"), dtype=np.float32) / 255


def analyze_frame(image, net, state, pixel_um=None):
    qc = audit({"input": image}, {"input": "new"}, {"input": "new"})["images"]["input"]
    if "flat" in qc["flags"]:
        raise ValueError("Flat frame. No meaningful segmentation is possible.")
    mask, metrics, counted = segment(net, image, state, pixel_um)
    raw_rows = metrics.pop("particles")
    screened = measure(counted, pixel_um)
    screened_rows = screened.pop("particles")
    metrics.update(
        screened=screened,
        count_rule=state.get("count_rule"),
        flips=state.get("flips", False),
        pixel_um=pixel_um,
        quality=qc,
        threshold=state["threshold"],
    )
    return mask, counted, metrics, raw_rows, screened_rows
