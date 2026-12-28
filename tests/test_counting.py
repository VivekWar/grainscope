import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from micro.__main__ import analyze
from micro.counting import (
    Rule,
    components,
    matched_regions,
    region_f1,
    screen,
    tune_counts,
)
from micro.evaluate import count_overlay, segment
from micro.model import UNet, calibrate, features, predict


def test_threshold_screening_and_dense_ids():
    p = np.zeros((12, 16), np.float32)
    p[0, 0] = 0.99  # too small
    p[1:3, 6:8] = 0.5  # too weak
    p[5:7, 2:4] = 0.3
    p[7, 4] = 0.8  # connected diagonally
    p[9:11, 12:14] = 0.9
    labels = screen(p, Rule(0.25, 0.75, 4))
    assert np.bincount(labels.ravel()).tolist() == [p.size - 9, 5, 4]
    assert labels[7, 4] == labels[6, 3] == 1
    assert labels[0, 0] == labels[1, 6] == 0
    assert labels.dtype == np.int32


def test_invalid_or_empty_cases():
    with pytest.raises(ValueError):
        Rule(0.8, 0.5, 1)
    with pytest.raises(ValueError):
        Rule(0.5, 0.6, 0)
    with pytest.raises(ValueError, match="Validation"):
        tune_counts([], 0.4)
    labels = screen(np.zeros((4, 4)), Rule(0.2, 0.75, 24))
    assert labels.max() == 0
    assert matched_regions(labels, labels).size == 0
    assert region_f1(0, 0, 0) == 1
    assert region_f1(0, 0, 5) == 0
    with pytest.raises(ValueError, match="shape"):
        matched_regions(labels, labels.T[:3])


def test_counts_can_agree_even_when_locations_do_not():
    truth, _ = components(np.array([[1, 1, 0, 0, 1, 1, 0, 0, 0, 0]]))
    pred, _ = components(np.array([[1, 1, 0, 0, 0, 0, 0, 0, 1, 1]]))
    assert matched_regions(pred, truth).tolist() == [True, False]
    assert region_f1(1, 2, 2) == 0.5


def test_strict_iou_threshold_and_merged_objects():
    truth = np.array([[1, 1, 0, 2, 2]])
    merged = np.array([[1, 1, 1, 1, 1]])
    assert not matched_regions(merged, truth).any()
    half = np.array([[1, 0, 0, 2, 2]])
    assert matched_regions(half, truth).tolist() == [False, True]
    assert matched_regions(truth, half).tolist() == [False, True]


def test_validation_grid_selects_real_regions():
    y = np.zeros((16, 16), bool)
    y[:5, :5] = True
    p = y.astype(float)
    p[9, 9] = 0.5
    best, table = tune_counts([(p, y)], 0.4)
    assert best in table and best["mae"] == 0 and best["f1"] == 1
    assert any(r["mae"] > 0 for r in table)
    labels = screen(p, Rule(best["low"], best["peak"], best["area"]))
    assert np.array_equal(labels > 0, y)


def test_overlay_marks_concave_regions_interior():
    labels = np.zeros((20, 20), np.int32)
    labels[2:18, 2:18] = 1
    labels[4:16, 4:16] = 0
    overlay = count_overlay(np.zeros_like(labels, dtype="uint8"), labels)
    dots = (overlay == [255, 214, 55]).all(-1)
    assert (dots & (labels == 1)).any()
    assert not dots[10, 10]


def test_flip_alignment_and_input_planes(monkeypatch):
    x = np.random.default_rng(8).random((35, 41), dtype=np.float32)
    assert features(x).shape == (3, *x.shape)
    assert np.isfinite(features(np.ones_like(x))).all()
    with pytest.raises(ValueError):
        features(x, 2)
    seen = []

    def identity(net, planes):
        seen.append(planes)
        return planes[0]

    monkeypatch.setattr("micro.model.forward_frame", identity)
    np.testing.assert_allclose(predict(UNet(3), x, flips=True), features(x)[0])
    assert len(seen) == 4


def test_analysis_uses_embedded_calibration(tmp_path):
    image = np.random.default_rng(8).integers(0, 255, (41, 37), dtype=np.uint8)
    path = tmp_path / "a.png"
    Image.fromarray(image).save(path)
    torch.manual_seed(1)
    net = UNet(3).to(memory_format=torch.channels_last).eval()
    state = dict(
        channels=3,
        threshold=0.4,
        flips=True,
        count_rule=dict(low=0.2, peak=0.45, area=4),
        val_ids=["v"],
    )
    torch.save(dict(model=net.state_dict(), **state), tmp_path / "model.pt")
    with pytest.raises(ValueError, match="validation partition"):
        calibrate(tmp_path, [])
    out = tmp_path / "out"
    m = analyze(path, tmp_path / "model.pt", out, 0.5)
    mask, expected, labels = segment(net, image.astype(np.float32) / 255, state)
    assert np.array_equal(np.load(out / "counted-labels.npy"), labels)
    assert np.array_equal(np.asarray(Image.open(out / "mask.png")) > 0, mask)
    assert json.loads((out / "measurements.json").read_text()) == m
    assert m["count_rule"] == state["count_rule"] and m["flips"]
    assert m["count"] == expected["count"]
    with (out / "counted-regions.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == m["screened_count"] == int(labels.max()) == m["screened"]["count"]
