import json
import math

import numpy as np
import pytest

from micro.measure import measure


def test_zero_objects_uncalibrated_and_calibrated():
    labels = np.zeros((16, 20), dtype=np.int32)
    uncal = measure(labels)
    assert uncal == {
        "count": 0,
        "border_count": 0,
        "area_fraction": 0.0,
        "median_diameter_px": None,
        "median_diameter_um": None,
        "particles": [],
    }
    json.dumps(uncal, allow_nan=False)

    cal = measure(labels, pixel_um=0.5)
    assert cal["median_diameter_px"] is None
    assert cal["median_diameter_um"] is None


def test_counts_centroids_borders_and_calibration():
    labels = np.zeros((20, 20), dtype=np.uint16)
    labels[0:2, 5:7] = 2  # border, area 4
    labels[4:6, 4:6] = 7  # interior, area 4, centroid (x=4.5, y=4.5)
    labels[10:14, 10:14] = 15  # interior, area 16, centroid (x=11.5, y=11.5)

    uncal = measure(labels)
    json.dumps(uncal, allow_nan=False)
    assert uncal["count"] == 3
    assert uncal["border_count"] == 1
    assert math.isclose(uncal["area_fraction"], 24 / 400)

    expected_med_px = 0.5 * (2.0 * math.sqrt(4 / math.pi) + 2.0 * math.sqrt(16 / math.pi))
    assert math.isclose(uncal["median_diameter_px"], expected_med_px)
    assert uncal["median_diameter_um"] is None

    by_id = {p["id"]: p for p in uncal["particles"]}
    assert list(by_id) == [2, 7, 15]
    assert by_id[2]["border"] is True
    assert by_id[7]["border"] is False
    assert math.isclose(by_id[7]["x"], 4.5)
    assert math.isclose(by_id[7]["y"], 4.5)
    assert math.isclose(by_id[15]["x"], 11.5)
    assert math.isclose(by_id[15]["y"], 11.5)
    assert by_id[15]["area_px"] == 16
    assert math.isclose(by_id[15]["diameter_px"], 2.0 * math.sqrt(16 / math.pi))
    assert all(p["diameter_um"] is None for p in uncal["particles"])

    cal = measure(labels, pixel_um=0.25)
    json.dumps(cal, allow_nan=False)
    assert math.isclose(cal["median_diameter_um"], expected_med_px * 0.25)
    for p in cal["particles"]:
        assert math.isclose(p["diameter_um"], p["diameter_px"] * 0.25)


def test_only_border_objects_has_none_median():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[0:2, 0:2] = 1
    labels[8:10, 8:10] = 3

    result = measure(labels, pixel_um=0.5)
    assert result["count"] == 2
    assert result["border_count"] == 2
    assert math.isclose(result["area_fraction"], 8 / 100)
    assert result["median_diameter_px"] is None
    assert result["median_diameter_um"] is None


@pytest.mark.parametrize(
    ("labels", "pixel_um"),
    [
        (np.zeros((4, 4), dtype=np.float32), None),
        (np.zeros((4, 4), dtype=bool), None),
        (np.array([[0, -1], [0, 1]], dtype=np.int32), None),
        (np.zeros((4,), dtype=np.int32), None),
        (np.zeros((0, 4), dtype=np.int32), None),
        (np.zeros((4, 4), dtype=np.int32), 0.0),
        (np.zeros((4, 4), dtype=np.int32), -0.5),
        (np.zeros((4, 4), dtype=np.int32), float("nan")),
        (np.zeros((4, 4), dtype=np.int32), True),
    ],
)
def test_validation_errors(labels, pixel_um):
    with pytest.raises(ValueError):
        measure(labels, pixel_um=pixel_um)
