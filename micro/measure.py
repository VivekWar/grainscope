"""Instance-label morphology and calibration measurements for 2D microscopy masks."""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np


def _validate_pixel_um(pixel_um: float | None) -> float | None:
    if pixel_um is None:
        return None
    if isinstance(pixel_um, bool) or not isinstance(pixel_um, numbers.Real):
        raise ValueError("pixel_um must be a positive real number or None.")
    scale = float(pixel_um)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("pixel_um must be finite and strictly positive.")
    return scale


def measure(labels: np.ndarray, pixel_um: float | None = None) -> dict[str, Any]:
    """Measure foreground particle statistics from a 2D nonnegative integer label map."""
    arr = np.asarray(labels)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("labels must be a non-empty 2D integer array.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("labels must have an integer dtype.")
    if arr.dtype.kind == "i" and int(arr.min()) < 0:
        raise ValueError("labels must contain only nonnegative integers.")
    scale = _validate_pixel_um(pixel_um)

    ys, xs = np.nonzero(arr)
    if ys.size == 0:
        return {
            "count": 0,
            "border_count": 0,
            "area_fraction": 0.0,
            "median_diameter_px": None,
            "median_diameter_um": None,
            "particles": [],
        }

    height, width = arr.shape
    unique_ids, inv = np.unique(arr[ys, xs], return_inverse=True)
    areas = np.bincount(inv)
    sum_y = np.bincount(inv, weights=ys.astype(np.float64))
    sum_x = np.bincount(inv, weights=xs.astype(np.float64))
    on_border = (ys == 0) | (ys == height - 1) | (xs == 0) | (xs == width - 1)
    border_mask = np.zeros(unique_ids.size, dtype=bool)
    border_mask[inv[on_border]] = True

    particles: list[dict[str, Any]] = []
    interior_diameters: list[float] = []
    for idx, label_id in enumerate(unique_ids):
        area_px = int(areas[idx])
        diameter_px = 2.0 * math.sqrt(area_px / math.pi)
        is_border = bool(border_mask[idx])
        particles.append(
            {
                "id": int(label_id),
                "area_px": area_px,
                "diameter_px": diameter_px,
                "x": float(sum_x[idx] / area_px),
                "y": float(sum_y[idx] / area_px),
                "border": is_border,
                "diameter_um": diameter_px * scale if scale is not None else None,
            }
        )
        if not is_border:
            interior_diameters.append(diameter_px)

    median_px = float(np.median(interior_diameters)) if interior_diameters else None
    median_um = (
        (median_px * scale if scale is not None else None) if median_px is not None else None
    )

    return {
        "count": len(particles),
        "border_count": int(np.count_nonzero(border_mask)),
        "area_fraction": float(ys.size / arr.size),
        "median_diameter_px": median_px,
        "median_diameter_um": median_um,
        "particles": particles,
    }
