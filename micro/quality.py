"""Image quality, duplicate, and split-leakage auditing for 2D microscopy frames."""

from __future__ import annotations

import hashlib
from itertools import combinations
from typing import Any

import numpy as np
from scipy.ndimage import laplace
from skimage.transform import resize

THUMB_SIZE = 32
FLAT_PTP_EPS = 1e-6
LOW_CONTRAST_THRESHOLD = 0.05
WEAK_FOCUS_THRESHOLD = 0.003
NEAR_DUP_CORR_THRESHOLD = 0.90
NEAR_DUP_MAD_THRESHOLD = 0.20


def _validate_inputs(
    images: dict[str, np.ndarray],
    splits: dict[str, str],
    groups: dict[str, str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    if not all(isinstance(k, str) for k in images):
        raise ValueError("Image IDs must be strings.")
    if set(splits) != set(images) or set(groups) != set(images):
        raise ValueError("splits and groups must have the same keys as images.")

    ids = sorted(images)
    normalized: dict[str, np.ndarray] = {}
    for img_id in ids:
        if not isinstance(splits[img_id], str) or not isinstance(groups[img_id], str):
            raise ValueError(f"Split and group names for '{img_id}' must be strings.")
        raw = np.asarray(images[img_id])
        if raw.ndim != 2 or raw.size == 0:
            raise ValueError(f"Image '{img_id}' must be a non-empty 2D array.")
        if not np.issubdtype(raw.dtype, np.floating):
            raise ValueError(f"Image '{img_id}' must have a floating-point dtype.")
        arr = np.ascontiguousarray(raw, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Image '{img_id}' contains non-finite values.")
        if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
            raise ValueError(f"Image '{img_id}' values must lie in [0, 1].")
        normalized[img_id] = arr
    return ids, normalized


def _image_digest(arr: np.ndarray) -> str:
    canonical = np.where(arr == 0.0, np.float32(0.0), arr)
    header = f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii")
    return hashlib.sha256(header + canonical.tobytes()).hexdigest()


def _analyze_image(arr: np.ndarray) -> tuple[dict[str, Any], bool]:
    focus = float(np.var(laplace(arr, mode="nearest"), dtype=np.float64))
    contrast = float(np.std(arr, dtype=np.float64))
    mean = float(np.mean(arr, dtype=np.float64))
    ptp = float(arr.max() - arr.min())
    low_clipped = float(np.mean(arr <= 0.0))
    high_clipped = float(np.mean(arr >= 1.0))
    clipped_fraction = float(np.mean((arr <= 0.0) | (arr >= 1.0)))
    p1, p5, p95, p99 = (float(v) for v in np.percentile(arr, [1, 5, 95, 99]))

    is_flat = ptp <= FLAT_PTP_EPS
    flags: list[str] = []
    if is_flat:
        flags.append("flat")
    if (low_clipped >= 0.05 and p95 < 0.5) or p99 <= 0.1 or mean < 0.05:
        flags.append("underexposed")
    if (high_clipped >= 0.05 and p5 > 0.5) or p1 >= 0.9 or mean > 0.95:
        flags.append("overexposed")
    if contrast < LOW_CONTRAST_THRESHOLD:
        flags.append("low_contrast")
    if focus < WEAK_FOCUS_THRESHOLD:
        flags.append("weak_focus")

    return (
        {
            "focus": focus,
            "contrast": contrast,
            "clipped_fraction": clipped_fraction,
            "flags": flags,
        },
        is_flat,
    )


def _find_near_duplicates(
    ids: list[str],
    images: dict[str, np.ndarray],
    flat_ids: set[str],
    exact_pairs: set[tuple[str, str]],
) -> list[list[str]]:
    valid_ids: list[str] = []
    thumbs: list[np.ndarray] = []
    unit_vecs: list[np.ndarray] = []

    for img_id in ids:
        if img_id in flat_ids:
            continue
        thumb = resize(
            images[img_id],
            (THUMB_SIZE, THUMB_SIZE),
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32, copy=False)
        flat_thumb = thumb.ravel()
        centered = flat_thumb - float(np.mean(flat_thumb, dtype=np.float64))
        norm = float(np.linalg.norm(centered))
        if norm <= FLAT_PTP_EPS:
            continue
        valid_ids.append(img_id)
        thumbs.append(flat_thumb)
        unit_vecs.append(centered / norm)

    if len(valid_ids) < 2:
        return []

    mat = np.vstack(unit_vecs)
    corr = mat @ mat.T
    near: list[list[str]] = []
    for i in range(len(valid_ids)):
        id_a = valid_ids[i]
        for j in range(i + 1, len(valid_ids)):
            id_b = valid_ids[j]
            if (id_a, id_b) in exact_pairs:
                continue
            if float(corr[i, j]) < NEAR_DUP_CORR_THRESHOLD:
                continue
            mad = float(np.mean(np.abs(thumbs[i] - thumbs[j]), dtype=np.float64))
            if mad <= NEAR_DUP_MAD_THRESHOLD:
                near.append([id_a, id_b])
    return near


def audit(
    images: dict[str, np.ndarray],
    splits: dict[str, str],
    groups: dict[str, str],
) -> dict[str, Any]:
    """Audit grayscale float32 microscopy images in [0, 1] for quality and leakage."""
    ids, normalized = _validate_inputs(images, splits, groups)

    metrics: dict[str, dict[str, Any]] = {}
    flat_ids: set[str] = set()
    by_digest: dict[str, list[str]] = {}
    by_group: dict[str, list[str]] = {}

    for img_id in ids:
        arr = normalized[img_id]
        info, is_flat = _analyze_image(arr)
        metrics[img_id] = info
        if is_flat:
            flat_ids.add(img_id)
        by_digest.setdefault(_image_digest(arr), []).append(img_id)
        by_group.setdefault(groups[img_id], []).append(img_id)

    duplicates = sorted(
        [a, b]
        for group_ids in by_digest.values()
        if len(group_ids) > 1
        for a, b in combinations(group_ids, 2)
    )
    exact_pairs = {(a, b) for a, b in duplicates}
    near_duplicates = _find_near_duplicates(ids, normalized, flat_ids, exact_pairs)

    leakage: list[dict[str, Any]] = []
    for a, b in duplicates:
        if splits[a] != splits[b]:
            leakage.append({"ids": [a, b], "reason": "exact_duplicate"})
    for a, b in near_duplicates:
        if splits[a] != splits[b]:
            leakage.append({"ids": [a, b], "reason": "near_duplicate"})
    for group_ids in by_group.values():
        if len(group_ids) < 2:
            continue
        for a, b in combinations(group_ids, 2):
            if splits[a] != splits[b]:
                leakage.append({"ids": [a, b], "reason": "same_group"})
    leakage.sort(key=lambda item: (tuple(item["ids"]), item["reason"]))

    return {
        "images": metrics,
        "duplicates": duplicates,
        "near_duplicates": near_duplicates,
        "leakage": leakage,
    }
