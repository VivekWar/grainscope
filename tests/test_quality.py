import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from micro.quality import audit


def _make_disks(
    seed: int, n: int = 10, size: int = 96, bg: float = 0.15, fg: float = 0.85
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size), bg, dtype=np.float32)
    yy, xx = np.ogrid[:size, :size]
    for _ in range(n):
        cy, cx = rng.integers(8, size - 8, size=2)
        r = int(rng.integers(5, 10))
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r**2] = float(rng.uniform(fg - 0.1, fg + 0.1))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_quality_metrics_flags_and_flat_frames():
    sharp = _make_disks(1)
    blurred = gaussian_filter(sharp, sigma=2.0).astype(np.float32)
    low_contrast = np.clip(0.5 + 0.08 * (sharp - sharp.mean()), 0.0, 1.0).astype(np.float32)
    dark = np.clip(sharp - 0.7, 0.0, 1.0).astype(np.float32)
    bright = np.clip(sharp + 0.7, 0.0, 1.0).astype(np.float32)
    flat_mid = np.full((64, 64), 0.5, dtype=np.float32)
    flat_dark = np.zeros((64, 64), dtype=np.float32)
    flat_bright = np.ones((64, 64), dtype=np.float32)

    images = {
        "sharp": sharp,
        "blurred": blurred,
        "low_contrast": low_contrast,
        "dark": dark,
        "bright": bright,
        "flat_mid": flat_mid,
        "flat_dark": flat_dark,
        "flat_bright": flat_bright,
    }
    splits = {k: "train" for k in images}
    groups = {k: k for k in images}

    report = audit(images, splits, groups)
    json.dumps(report, allow_nan=False)

    assert report["images"]["sharp"]["flags"] == []
    assert report["images"]["sharp"]["clipped_fraction"] == 0.0
    assert report["images"]["sharp"]["focus"] > report["images"]["blurred"]["focus"]
    assert "weak_focus" in report["images"]["blurred"]["flags"]
    assert "low_contrast" in report["images"]["low_contrast"]["flags"]
    assert "underexposed" in report["images"]["dark"]["flags"]
    assert "overexposed" in report["images"]["bright"]["flags"]

    assert {"flat", "low_contrast", "weak_focus"} <= set(report["images"]["flat_mid"]["flags"])
    assert "underexposed" not in report["images"]["flat_mid"]["flags"]
    assert "overexposed" not in report["images"]["flat_mid"]["flags"]
    assert report["images"]["flat_dark"]["clipped_fraction"] == 1.0
    assert {"flat", "underexposed"} <= set(report["images"]["flat_dark"]["flags"])
    assert report["images"]["flat_bright"]["clipped_fraction"] == 1.0
    assert {"flat", "overexposed"} <= set(report["images"]["flat_bright"]["flags"])

    # Flat frames must not be paired as near duplicates.
    flat_ids = {"flat_mid", "flat_dark", "flat_bright"}
    assert not any(set(pair) <= flat_ids for pair in report["near_duplicates"])


def test_duplicates_near_duplicates_and_leakage():
    rng = np.random.default_rng(7)
    base = _make_disks(10)
    near_noisy = np.clip(base + rng.normal(0.0, 0.02, base.shape).astype(np.float32), 0.0, 1.0)
    near_bright = np.clip(base + 0.05, 0.0, 1.0).astype(np.float32)
    unrelated_a = _make_disks(20)
    unrelated_b = 1.0 - base
    yy, xx = np.ogrid[:96, :96]
    circ_small = (((yy - 48) ** 2 + (xx - 48) ** 2 <= 14**2) * 0.7 + 0.15).astype(np.float32)
    circ_large = (((yy - 48) ** 2 + (xx - 48) ** 2 <= 22**2) * 0.7 + 0.15).astype(np.float32)

    images = {
        "a_train": base,
        "b_test_dup": base.copy(),
        "c_train_dup": base.copy(),
        "d_val_near": near_noisy,
        "e_train_near": near_bright,
        "f_test_group": unrelated_a,
        "g_train_group": unrelated_b,
        "h_val_c1": circ_small,
        "i_test_c2": circ_large,
    }
    splits = {
        "a_train": "train",
        "b_test_dup": "test",
        "c_train_dup": "train",
        "d_val_near": "val",
        "e_train_near": "train",
        "f_test_group": "test",
        "g_train_group": "train",
        "h_val_c1": "val",
        "i_test_c2": "test",
    }
    groups = {
        "a_train": "g1",
        "b_test_dup": "g2",
        "c_train_dup": "g3",
        "d_val_near": "g4",
        "e_train_near": "g5",
        "f_test_group": "shared",
        "g_train_group": "shared",
        "h_val_c1": "g6",
        "i_test_c2": "g7",
    }

    report = audit(images, splits, groups)
    json.dumps(report, allow_nan=False)

    assert ["a_train", "b_test_dup"] in report["duplicates"]
    assert ["a_train", "c_train_dup"] in report["duplicates"]
    assert ["a_train", "b_test_dup"] not in report["near_duplicates"]
    assert ["a_train", "d_val_near"] in report["near_duplicates"]
    assert ["a_train", "e_train_near"] in report["near_duplicates"]
    assert ["a_train", "f_test_group"] not in report["near_duplicates"]
    assert ["a_train", "g_train_group"] not in report["near_duplicates"]
    assert ["h_val_c1", "i_test_c2"] not in report["near_duplicates"]

    leak_set = {(tuple(item["ids"]), item["reason"]) for item in report["leakage"]}
    assert (("a_train", "b_test_dup"), "exact_duplicate") in leak_set
    assert (("a_train", "d_val_near"), "near_duplicate") in leak_set
    assert (("f_test_group", "g_train_group"), "same_group") in leak_set
    # Same-split pairs must not be flagged as leakage.
    assert (("a_train", "c_train_dup"), "exact_duplicate") not in leak_set
    assert (("a_train", "e_train_near"), "near_duplicate") not in leak_set


def test_empty_and_validation_errors():
    assert audit({}, {}, {}) == {
        "images": {},
        "duplicates": [],
        "near_duplicates": [],
        "leakage": [],
    }
    valid = {"a": np.full((8, 8), 0.5, dtype=np.float32)}
    with pytest.raises(ValueError):
        audit(valid, {}, {"a": "g"})
    with pytest.raises(ValueError):
        audit({"a": np.full((8, 8), 1.2, dtype=np.float32)}, {"a": "train"}, {"a": "g"})
    with pytest.raises(ValueError):
        audit({"a": np.zeros((8, 8), dtype=np.uint8)}, {"a": "train"}, {"a": "g"})
