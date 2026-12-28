"""Deterministic tests for standalone microscopy tile registration and stitching."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from micro.mosaic import _register_pair, stitch


def _make_texture(height: int, width: int, seed: int) -> np.ndarray:
    """Create a deterministic synthetic materials-like grayscale field in [0.1, 0.9]."""
    rng = np.random.default_rng(seed)
    coarse = gaussian_filter(rng.standard_normal((height, width)), sigma=3.5)
    fine = gaussian_filter(rng.standard_normal((height, width)), sigma=1.1)
    field = 0.65 * coarse / coarse.std() + 0.35 * fine / fine.std()
    yy, xx = np.mgrid[0:height, 0:width]
    for _ in range(max(12, (height * width) // 2500)):
        cy = rng.uniform(0, height)
        cx = rng.uniform(0, width)
        rad = rng.uniform(3.0, 9.0)
        amp = rng.uniform(-1.8, 1.8)
        field += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * rad**2))
    lo, hi = float(field.min()), float(field.max())
    norm = (field - lo) / max(hi - lo, 1e-6)
    return (0.1 + 0.8 * norm).astype(np.float32)


def _extract_grid_tiles(
    base: np.ndarray,
    rows: int,
    cols: int,
    tile_h: int,
    tile_w: int,
    step_y: int,
    step_x: int,
    jitters: list[tuple[int, int]],
    nominal_offset: tuple[int, int] = (0, 0),
    offsets: list[float] | None = None,
    noise_std: float = 0.0,
    seed: int = 123,
) -> tuple[list[np.ndarray], list[tuple[int, int]], list[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    oy0, ox0 = nominal_offset
    margin = 16
    tiles: list[np.ndarray] = []
    nom_origins: list[tuple[int, int]] = []
    true_origins: list[tuple[int, int]] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            nom_y = oy0 + r * step_y
            nom_x = ox0 + c * step_x
            jy, jx = jitters[idx]
            ty = margin + r * step_y + jy
            tx = margin + c * step_x + jx
            patch = base[ty : ty + tile_h, tx : tx + tile_w].copy()
            if offsets is not None:
                patch = patch + np.float32(offsets[idx])
            if noise_std > 0.0:
                patch = patch + rng.normal(0.0, noise_std, size=patch.shape).astype(np.float32)
            tiles.append(np.clip(patch, 0.0, 1.0).astype(np.float32))
            nom_origins.append((nom_y, nom_x))
            true_origins.append((oy0 + r * step_y + jy, ox0 + c * step_x + jx))
            idx += 1
    return tiles, nom_origins, true_origins


def _anchor_expected(
    true_origins: list[tuple[int, int]],
    nom_origin_0: tuple[int, int],
) -> list[tuple[int, int]]:
    dy = nom_origin_0[0] - true_origins[0][0]
    dx = nom_origin_0[1] - true_origins[0][1]
    return [(y + dy, x + dx) for y, x in true_origins]


def _assert_json_safe_diagnostics(diag: dict[str, object]) -> None:
    encoded = json.dumps(diag)
    decoded = json.loads(encoded)
    assert type(diag["accepted_edges"]) is int
    assert type(diag["rejected_edges"]) is int
    assert type(diag["canvas_origin"]) is list
    assert len(diag["canvas_origin"]) == 2
    assert all(type(v) is int for v in diag["canvas_origin"])
    assert type(diag["confidence"]) is float
    assert 0.0 <= diag["confidence"] <= 1.0
    assert decoded["accepted_edges"] == diag["accepted_edges"]
    assert decoded["rejected_edges"] == diag["rejected_edges"]
    assert decoded["canvas_origin"] == diag["canvas_origin"]


def test_single_tile_passthrough() -> None:
    tile = _make_texture(64, 80, seed=1)
    image, origins, diag = stitch([tile], [(12, 34)])

    assert image.dtype == np.float32
    np.testing.assert_array_equal(image, tile)
    assert origins == [(12, 34)]
    assert diag["accepted_edges"] == 0
    assert diag["rejected_edges"] == 0
    assert diag["canvas_origin"] == [12, 34]
    assert diag["confidence"] == 1.0
    _assert_json_safe_diagnostics(diag)


def test_2x2_jitter_and_intensity_offsets() -> None:
    base = _make_texture(220, 220, seed=7)
    jitters = [(0, 0), (-3, 4), (5, -2), (2, 3)]
    offsets = [0.0, 0.08, -0.07, 0.05]
    tiles, nom, true_orig = _extract_grid_tiles(
        base, 2, 2, 80, 80, 60, 60, jitters, nominal_offset=(10, 20), offsets=offsets
    )

    image, refined, diag = stitch(tiles, nom, max_shift=8)
    expected = _anchor_expected(true_orig, nom[0])

    assert image.dtype == np.float32
    assert np.all(np.isfinite(image))
    assert refined == expected
    assert refined[0] == nom[0]
    min_y = min(y for y, _ in refined)
    min_x = min(x for _, x in refined)
    max_y = max(y + 80 for y, _ in refined)
    max_x = max(x + 80 for _, x in refined)
    assert image.shape == (max_y - min_y, max_x - min_x)
    assert diag["canvas_origin"] == [min_y, min_x]
    assert diag["accepted_edges"] == 4
    assert diag["rejected_edges"] == 0
    assert diag["confidence"] > 0.9
    _assert_json_safe_diagnostics(diag)


def test_2x2_exact_reconstruction_and_negative_canvas_origin() -> None:
    base = _make_texture(220, 220, seed=11)
    jitters = [(0, 0), (-4, -3), (2, -5), (-2, -4)]
    tiles, nom, true_orig = _extract_grid_tiles(base, 2, 2, 80, 80, 60, 60, jitters)

    image, refined, diag = stitch(tiles, nom, max_shift=8)
    expected = _anchor_expected(true_orig, nom[0])
    assert refined == expected

    min_y = min(y for y, _ in refined)
    min_x = min(x for _, x in refined)
    assert diag["canvas_origin"] == [min_y, min_x]
    assert min_y < 0 and min_x < 0

    covered = np.zeros(image.shape, dtype=bool)
    for y, x in refined:
        covered[y - min_y : y - min_y + 80, x - min_x : x - min_x + 80] = True
    crop_y = 16 + min_y
    crop_x = 16 + min_x
    truth = base[crop_y : crop_y + image.shape[0], crop_x : crop_x + image.shape[1]]
    np.testing.assert_allclose(image[covered], truth[covered], atol=1e-6)
    np.testing.assert_array_equal(image[~covered], 0.0)


def test_larger_3x3_mosaic_with_jitter_noise_and_offsets() -> None:
    base = _make_texture(280, 280, seed=21)
    jitters = [
        (0, 0),
        (2, -3),
        (-1, 2),
        (-3, 2),
        (4, -2),
        (1, 3),
        (2, 1),
        (-2, -4),
        (3, 2),
    ]
    offsets = [0.0, 0.05, -0.04, 0.03, -0.06, 0.04, -0.03, 0.06, -0.05]
    tiles, nom, true_orig = _extract_grid_tiles(
        base,
        3,
        3,
        80,
        80,
        60,
        60,
        jitters,
        nominal_offset=(100, 50),
        offsets=offsets,
        noise_std=0.01,
        seed=99,
    )

    image, refined, diag = stitch(tiles, nom, max_shift=8)
    expected = _anchor_expected(true_orig, nom[0])

    assert image.dtype == np.float32
    assert refined == expected
    assert refined[0] == (100, 50)
    assert diag["accepted_edges"] == 12
    assert diag["rejected_edges"] == 0
    assert diag["confidence"] > 0.8
    _assert_json_safe_diagnostics(diag)


def test_3x4_rectangular_tiles_with_cumulative_drift() -> None:
    base = _make_texture(240, 340, seed=31)
    jitters = [
        (0, 0),
        (0, 4),
        (1, 8),
        (2, 12),  # exceeds max_shift=8 globally while each edge delta is <= 4
        (2, 1),
        (2, 5),
        (3, 9),
        (4, 13),
        (4, 2),
        (4, 6),
        (5, 10),
        (6, 14),
    ]
    tiles, nom, true_orig = _extract_grid_tiles(base, 3, 4, 64, 80, 48, 60, jitters)

    image, refined, diag = stitch(tiles, nom, max_shift=8)
    expected = _anchor_expected(true_orig, nom[0])

    assert image.dtype == np.float32
    assert refined == expected
    assert diag["accepted_edges"] == 17
    assert diag["rejected_edges"] == 0
    assert diag["confidence"] > 0.9
    _assert_json_safe_diagnostics(diag)


def test_all_flat_tiles_fallback_to_nominal() -> None:
    tiles = [np.full((64, 64), v, dtype=np.float32) for v in (0.2, 0.4, 0.6, 0.8)]
    nom = [(0, 0), (0, 48), (48, 0), (48, 48)]

    image, refined, diag = stitch(tiles, nom, max_shift=8)

    assert image.dtype == np.float32
    assert image.shape == (112, 112)
    assert np.all(np.isfinite(image))
    assert refined == nom
    assert diag["accepted_edges"] == 0
    assert diag["rejected_edges"] == 4
    assert diag["canvas_origin"] == [0, 0]
    assert diag["confidence"] == 0.0
    assert diag["fallback_to_nominal"] is True
    _assert_json_safe_diagnostics(diag)


def test_single_flat_tile_in_2x2() -> None:
    base = _make_texture(220, 220, seed=42)
    jitters = [(0, 0), (2, -3), (0, 0), (-2, 4)]
    tiles, nom, true_orig = _extract_grid_tiles(base, 2, 2, 80, 80, 60, 60, jitters)
    tiles[2] = np.full((80, 80), 0.5, dtype=np.float32)

    image, refined, diag = stitch(tiles, nom, max_shift=8)
    expected = _anchor_expected(true_orig, nom[0])

    assert image.dtype == np.float32
    assert refined[0] == nom[0]
    assert refined[1] == expected[1]
    assert refined[2] == nom[2]  # isolated flat tile stays at nominal
    assert refined[3] == expected[3]
    assert diag["accepted_edges"] == 2
    assert diag["rejected_edges"] == 2
    assert 0.0 < diag["confidence"] < 0.8
    assert diag["fallback_to_nominal"] is False
    _assert_json_safe_diagnostics(diag)


def test_disconnected_textured_pair_component() -> None:
    base = _make_texture(220, 220, seed=55)
    jitters = [(0, 0), (0, 0), (1, -2), (-2, 3)]
    tiles, nom, true_orig = _extract_grid_tiles(base, 2, 2, 80, 80, 60, 60, jitters)
    tiles[0] = np.full((80, 80), 0.3, dtype=np.float32)
    tiles[1] = np.full((80, 80), 0.7, dtype=np.float32)

    image, refined, diag = stitch(tiles, nom, max_shift=8)

    assert image.dtype == np.float32
    assert refined[0] == nom[0]
    assert refined[1] == nom[1]
    assert refined[2] == nom[2]  # lowest index of disconnected component anchored
    assert (refined[3][0] - refined[2][0], refined[3][1] - refined[2][1]) == (
        true_orig[3][0] - true_orig[2][0],
        true_orig[3][1] - true_orig[2][1],
    )
    assert diag["accepted_edges"] == 1
    assert diag["rejected_edges"] == 3
    assert diag["connected_components"] == 3
    assert 0.0 <= diag["confidence"] <= 1.0
    _assert_json_safe_diagnostics(diag)


def test_ambiguous_periodic_and_striped_tiles_rejected() -> None:
    yy, xx = np.mgrid[0:80, 0:140]
    stripes = (0.5 + 0.4 * np.sin(2.0 * np.pi * xx / 10.0)).astype(np.float32)
    periodic = (
        0.5 + 0.2 * np.sin(2.0 * np.pi * xx / 6.0) + 0.2 * np.sin(2.0 * np.pi * yy / 6.0)
    ).astype(np.float32)
    nom = [(0, 0), (0, 60)]

    for field in (stripes, periodic):
        tiles = [field[:, :80].copy(), field[:, 60:140].copy()]
        _, refined, diag = stitch(tiles, nom, max_shift=8)
        assert refined == nom
        assert diag["accepted_edges"] == 0
        assert diag["rejected_edges"] == 1
        assert diag["confidence"] == 0.0
        _assert_json_safe_diagnostics(diag)


def test_feather_blending_smooth_seam() -> None:
    left = np.full((32, 64), 0.2, dtype=np.float32)
    right = np.full((32, 64), 0.8, dtype=np.float32)

    image, refined, diag = stitch([left, right], [(0, 0), (0, 48)], max_shift=8)

    assert refined == [(0, 0), (0, 48)]
    assert diag["accepted_edges"] == 0
    assert image.shape == (32, 112)
    np.testing.assert_allclose(image[:, :48], 0.2, atol=1e-6)
    np.testing.assert_allclose(image[:, 64:], 0.8, atol=1e-6)
    seam = image[16, 48:64]
    assert np.all(np.diff(seam) > 0.0)
    assert 0.2 < float(seam[0]) < 0.25
    assert 0.75 < float(seam[-1]) < 0.8


def test_non_overlapping_and_zero_max_shift() -> None:
    t0 = _make_texture(64, 64, seed=3)
    t1 = _make_texture(64, 64, seed=4)
    image, refined, diag = stitch([t0, t1], [(0, 0), (0, 100)], max_shift=8)
    assert image.shape == (64, 164)
    assert refined == [(0, 0), (0, 100)]
    assert diag["accepted_edges"] == 0
    assert diag["rejected_edges"] == 0
    assert diag["confidence"] == 0.0
    np.testing.assert_array_equal(image[:, 64:100], 0.0)

    base = _make_texture(120, 160, seed=5)
    pair = [base[:64, :64].copy(), base[:64, 48:112].copy()]
    _, refined2, diag2 = stitch(pair, [(0, 0), (0, 48)], max_shift=0)
    assert refined2 == [(0, 0), (0, 48)]
    assert diag2["accepted_edges"] == 1
    assert diag2["rejected_edges"] == 0


def test_register_pair_matches_bruteforce_zncc() -> None:
    base = _make_texture(120, 140, seed=77)
    a = base[10:74, 10:74]
    b = base[12:76, 56:120] + np.float32(0.11)  # true shift relative to (0, 48) is (2, -2)
    dy0, dx0, max_shift = 0, 48, 5

    result = _register_pair(a, b, dy0, dx0, max_shift)
    assert result is not None
    sy, sx, _, score = result

    best_score = -np.inf
    best_shift = (0, 0)
    h, w = a.shape
    for cand_sy in range(-max_shift, max_shift + 1):
        for cand_sx in range(-max_shift, max_shift + 1):
            dy, dx = dy0 + cand_sy, dx0 + cand_sx
            pa = a[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)].astype(np.float64)
            pb = b[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)].astype(np.float64)
            pa = pa - pa.mean()
            pb = pb - pb.mean()
            zncc = float(np.sum(pa * pb) / np.sqrt(np.sum(pa * pa) * np.sum(pb * pb)))
            if zncc > best_score:
                best_score = zncc
                best_shift = (cand_sy, cand_sx)

    assert (sy, sx) == best_shift == (2, -2)
    assert np.isclose(score, best_score, atol=1e-9)


def test_invalid_inputs_raise() -> None:
    tile = _make_texture(32, 32, seed=9)
    with pytest.raises(ValueError):
        stitch([], [])
    with pytest.raises(ValueError):
        stitch([tile], [(0, 0), (0, 16)])
    with pytest.raises(ValueError):
        stitch([tile, tile[:16, :]], [(0, 0), (0, 16)])
    with pytest.raises(ValueError):
        stitch([tile], [(0, 0)], max_shift=-1)
    with pytest.raises(ValueError):
        stitch([np.zeros((2, 32, 32), dtype=np.float32)], [(0, 0)])
    bad = tile.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        stitch([bad], [(0, 0)])
