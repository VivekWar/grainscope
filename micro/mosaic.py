"""Standalone grayscale tile registration and stitching for materials microscopy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import correlate
from scipy.sparse.csgraph import connected_components

_MIN_SCORE = 0.5
_MIN_STD = 2e-3
_MIN_MARGIN = 0.08
_MIN_SURFACE_SPREAD = 0.05
_MIN_OVERLAP_PX = 4


def _validate_inputs(
    tiles: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    max_shift: int,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int, tuple[int, int]]:
    if isinstance(max_shift, bool) or not isinstance(max_shift, (int, np.integer)):
        raise ValueError("max_shift must be a non-negative integer.")
    shift = int(max_shift)
    if shift < 0:
        raise ValueError("max_shift must be a non-negative integer.")

    tile_list = list(tiles)
    origin_list = list(origins)
    if not tile_list or len(tile_list) != len(origin_list):
        raise ValueError("tiles and origins must be non-empty sequences of equal length.")

    arrays: list[np.ndarray] = []
    ref_shape: tuple[int, int] | None = None
    for idx, tile in enumerate(tile_list):
        arr = np.asarray(tile, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"tile {idx} must be a non-empty 2D array.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"tile {idx} contains non-finite values.")
        if ref_shape is None:
            ref_shape = (int(arr.shape[0]), int(arr.shape[1]))
        elif arr.shape != ref_shape:
            raise ValueError(f"tile {idx} shape {arr.shape} does not match {ref_shape}.")
        arrays.append(arr)

    norm_origins: list[tuple[int, int]] = []
    for idx, orig in enumerate(origin_list):
        if len(orig) != 2:
            raise ValueError(f"origin {idx} must be an integer (y, x) pair.")
        y, x = orig
        if (
            isinstance(y, bool)
            or isinstance(x, bool)
            or not isinstance(y, (int, np.integer))
            or not isinstance(x, (int, np.integer))
        ):
            raise ValueError(f"origin {idx} coordinates must be integers.")
        norm_origins.append((int(y), int(x)))

    assert ref_shape is not None
    return arrays, norm_origins, shift, ref_shape


def _is_cardinal_neighbor(dy0: int, dx0: int, h: int, w: int) -> bool:
    ov_y = h - abs(dy0)
    ov_x = w - abs(dx0)
    if ov_y <= 0 or ov_x <= 0:
        return False
    ry = abs(dy0) / h
    rx = abs(dx0) / w
    is_horiz = ov_y >= 0.5 * h and rx > 2.0 * ry
    is_vert = ov_x >= 0.5 * w and ry > 2.0 * rx
    return is_horiz or is_vert


def _integral_image(arr: np.ndarray) -> np.ndarray:
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return out


def _box_sum(
    ii: np.ndarray,
    r0: np.ndarray,
    r1: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
) -> np.ndarray:
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def _register_pair(
    tile_a: np.ndarray,
    tile_b: np.ndarray,
    dy0: int,
    dx0: int,
    max_shift: int,
) -> tuple[int, int, float, float] | None:
    """Return (sy, sx, weight, score) for j relative to i, or None if rejected."""
    h, w = tile_a.shape
    ov0_h = h - abs(dy0)
    ov0_w = w - abs(dx0)
    if ov0_h < _MIN_OVERLAP_PX or ov0_w < _MIN_OVERLAP_PX:
        return None

    min_ov_h = max(_MIN_OVERLAP_PX, ov0_h // 3)
    min_ov_w = max(_MIN_OVERLAP_PX, ov0_w // 3)
    dy_min, dy_max = dy0 - max_shift, dy0 + max_shift
    dx_min, dx_max = dx0 - max_shift, dx0 + max_shift

    ar0, ar1 = max(0, dy_min), min(h, h + dy_max)
    ac0, ac1 = max(0, dx_min), min(w, w + dx_max)
    br0, br1 = max(0, -dy_max), min(h, h - dy_min)
    bc0, bc1 = max(0, -dx_max), min(w, w - dx_min)
    if ar1 <= ar0 or ac1 <= ac0 or br1 <= br0 or bc1 <= bc0:
        return None

    a = tile_a[ar0:ar1, ac0:ac1].astype(np.float64, copy=True)
    b = tile_b[br0:br1, bc0:bc1].astype(np.float64, copy=True)
    a -= a.mean()
    b -= b.mean()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None

    corr = correlate(a, b, mode="full")
    ii_a, ii_a2 = _integral_image(a), _integral_image(a * a)
    ii_b, ii_b2 = _integral_image(b), _integral_image(b * b)

    dys = np.arange(dy_min, dy_max + 1)
    dxs = np.arange(dx_min, dx_max + 1)
    dy_grid, dx_grid = np.meshgrid(dys, dxs, indexing="ij")

    g_ar0 = np.maximum(0, dy_grid)
    g_ar1 = np.minimum(h, h + dy_grid)
    g_ac0 = np.maximum(0, dx_grid)
    g_ac1 = np.minimum(w, w + dx_grid)
    ov_h = g_ar1 - g_ar0
    ov_w = g_ac1 - g_ac0
    area = ov_h * ov_w
    valid = (ov_h >= min_ov_h) & (ov_w >= min_ov_w)
    if not np.any(valid):
        return None

    la_r0 = np.clip(g_ar0 - ar0, 0, a.shape[0])
    la_r1 = np.clip(g_ar1 - ar0, 0, a.shape[0])
    la_c0 = np.clip(g_ac0 - ac0, 0, a.shape[1])
    la_c1 = np.clip(g_ac1 - ac0, 0, a.shape[1])
    lb_r0 = np.clip(g_ar0 - dy_grid - br0, 0, b.shape[0])
    lb_r1 = np.clip(g_ar1 - dy_grid - br0, 0, b.shape[0])
    lb_c0 = np.clip(g_ac0 - dx_grid - bc0, 0, b.shape[1])
    lb_c1 = np.clip(g_ac1 - dx_grid - bc0, 0, b.shape[1])

    cu = np.clip(b.shape[0] - 1 + dy_grid + br0 - ar0, 0, corr.shape[0] - 1)
    cv = np.clip(b.shape[1] - 1 + dx_grid + bc0 - ac0, 0, corr.shape[1] - 1)

    n_ov = np.maximum(area, 1).astype(np.float64)
    sa = _box_sum(ii_a, la_r0, la_r1, la_c0, la_c1)
    sa2 = _box_sum(ii_a2, la_r0, la_r1, la_c0, la_c1)
    sb = _box_sum(ii_b, lb_r0, lb_r1, lb_c0, lb_c1)
    sb2 = _box_sum(ii_b2, lb_r0, lb_r1, lb_c0, lb_c1)

    var_a = np.maximum(sa2 - (sa * sa) / n_ov, 0.0)
    var_b = np.maximum(sb2 - (sb * sb) / n_ov, 0.0)
    valid &= (np.sqrt(var_a / n_ov) >= _MIN_STD) & (np.sqrt(var_b / n_ov) >= _MIN_STD)
    if not np.any(valid):
        return None

    denom = np.sqrt(var_a * var_b)
    cov = corr[cu, cv] - (sa * sb) / n_ov
    scores = np.full(dy_grid.shape, -np.inf, dtype=np.float64)
    scores[valid] = np.clip(cov[valid] / denom[valid], -1.0, 1.0)

    best_iy, best_ix = np.unravel_index(int(np.argmax(scores)), scores.shape)
    best_score = float(scores[best_iy, best_ix])
    if best_score < _MIN_SCORE:
        return None

    if max_shift > 0:
        local_max = maximum_filter(scores, size=3, mode="constant", cval=-np.inf)
        iy_idx, ix_idx = np.indices(scores.shape)
        dist = np.maximum(np.abs(iy_idx - best_iy), np.abs(ix_idx - best_ix))
        other_peaks = valid & (scores >= local_max) & (dist >= 2)
        if np.any(other_peaks):
            margin = best_score - float(np.max(scores[other_peaks]))
            if margin < _MIN_MARGIN:
                return None
        else:
            median_score = float(np.median(scores[valid]))
            if max_shift >= 2 and (best_score - median_score) < _MIN_SURFACE_SPREAD:
                return None
            margin = max(0.0, best_score - median_score)
    else:
        margin = best_score

    sy = int(dy_grid[best_iy, best_ix] - dy0)
    sx = int(dx_grid[best_iy, best_ix] - dx0)
    best_area = float(area[best_iy, best_ix])
    weight = float((best_score**2) * max(_MIN_SURFACE_SPREAD, margin) * np.sqrt(best_area))
    return sy, sx, weight, best_score


def _solve_offsets(
    n: int,
    edges: list[tuple[int, int, int, int, float, float]],
) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Solve weighted least-squares residual shifts per connected component."""
    delta_y = np.zeros(n, dtype=np.float64)
    delta_x = np.zeros(n, dtype=np.float64)
    if not edges:
        return delta_y, delta_x, n, 1, 0.0

    adj = np.zeros((n, n), dtype=np.int8)
    for i, j, *_ in edges:
        adj[i, j] = 1
        adj[j, i] = 1
    n_comp, labels = connected_components(adj, directed=False)
    main_count = int(np.sum(labels == labels[0]))

    for comp_id in range(n_comp):
        nodes = [int(k) for k in np.flatnonzero(labels == comp_id)]
        if len(nodes) <= 1:
            continue
        anchor = nodes[0]  # tile 0 for the main component, lowest index otherwise
        free_nodes = [k for k in nodes if k != anchor]
        node_idx = {k: pos for pos, k in enumerate(free_nodes)}
        comp_edges = [e for e in edges if labels[e[0]] == comp_id]

        mat = np.zeros((len(comp_edges), len(free_nodes)), dtype=np.float64)
        rhs_y = np.zeros(len(comp_edges), dtype=np.float64)
        rhs_x = np.zeros(len(comp_edges), dtype=np.float64)
        for row, (i, j, sy, sx, weight, _) in enumerate(comp_edges):
            sw = np.sqrt(weight)
            if i != anchor:
                mat[row, node_idx[i]] = -sw
            if j != anchor:
                mat[row, node_idx[j]] = sw
            rhs_y[row] = sw * sy
            rhs_x[row] = sw * sx

        sol_y, *_ = np.linalg.lstsq(mat, rhs_y, rcond=None)
        sol_x, *_ = np.linalg.lstsq(mat, rhs_x, rcond=None)
        for k, pos in node_idx.items():
            delta_y[k] = sol_y[pos]
            delta_x[k] = sol_x[pos]

    sq_err = 0.0
    for i, j, sy, sx, *_ in edges:
        ey = (delta_y[j] - delta_y[i]) - sy
        ex = (delta_x[j] - delta_x[i]) - sx
        sq_err += ey * ey + ex * ex
    rms_residual = float(np.sqrt(sq_err / len(edges)))
    return delta_y, delta_x, int(n_comp), main_count, rms_residual


def _feather_blend(
    tiles: list[np.ndarray],
    origins: list[tuple[int, int]],
) -> tuple[np.ndarray, list[int]]:
    h, w = tiles[0].shape
    min_y = min(y for y, _ in origins)
    min_x = min(x for _, x in origins)
    max_y = max(y + h for y, _ in origins)
    max_x = max(x + w for _, x in origins)

    wy = np.minimum(
        np.arange(h, dtype=np.float64) + 0.5, h - 0.5 - np.arange(h, dtype=np.float64)
    )
    wx = np.minimum(
        np.arange(w, dtype=np.float64) + 0.5, w - 0.5 - np.arange(w, dtype=np.float64)
    )
    feather = np.outer(wy, wx)
    feather /= feather.max()

    accum = np.zeros((max_y - min_y, max_x - min_x), dtype=np.float64)
    weights = np.zeros_like(accum)
    for tile, (y, x) in zip(tiles, origins):
        oy, ox = y - min_y, x - min_x
        accum[oy : oy + h, ox : ox + w] += tile.astype(np.float64) * feather
        weights[oy : oy + h, ox : ox + w] += feather

    canvas = np.zeros_like(accum)
    nonzero = weights > 0.0
    canvas[nonzero] = accum[nonzero] / weights[nonzero]
    return canvas.astype(np.float32), [int(min_y), int(min_x)]


def stitch(
    tiles: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    max_shift: int = 8,
) -> tuple[np.ndarray, list[tuple[int, int]], dict[str, object]]:
    """Register and feather-blend overlapping grayscale microscopy tiles.

    Neighboring horizontal and vertical overlaps around the nominal ``origins``
    are refined within ``[-max_shift, max_shift]`` using zero-mean normalized
    cross-correlation (robust to constant intensity offsets and linear gain).
    Low-texture, low-correlation, and ambiguous (e.g., periodic or striped)
    matches are rejected. Accepted pairwise shifts are solved with global
    weighted least squares anchored to tile 0.

    Fallback to nominal:
        - When ``tiles`` contains a single tile, it is returned unchanged at
          its nominal origin with ``confidence=1.0``.
        - Flat tiles or tiles with no accepted neighbor edges form isolated
          components and remain at their nominal origins.
        - If all candidate edges are rejected (or no cardinal overlaps exist),
          every tile falls back to its nominal origin with ``confidence=0.0``
          and ``fallback_to_nominal=True``.
        - Disconnected multi-tile components not reachable from tile 0 are
          solved internally with their lowest-index tile anchored to its
          nominal origin.

    Args:
        tiles: Non-empty sequence of same-shape 2D float32 arrays in [0, 1].
        origins: Matching sequence of integer ``(y, x)`` nominal top-left origins.
        max_shift: Maximum integer search radius (in pixels) per axis around nominal.

    Returns:
        ``(image, refined_origins, diagnostics)`` where ``image`` is a float32
        canvas cropped to the union of refined tile bounds, ``refined_origins``
        is a list of integer ``(y, x)`` tuples with tile 0 anchored to its
        nominal origin, and ``diagnostics`` is a JSON-safe dict containing
        ``accepted_edges``, ``rejected_edges``, ``canvas_origin``,
        ``confidence``, ``rms_residual``, ``connected_components``, and
        ``fallback_to_nominal``.
    """
    tile_arrays, nom_origins, shift, (h, w) = _validate_inputs(tiles, origins, max_shift)
    n = len(tile_arrays)

    if n == 1:
        y0, x0 = nom_origins[0]
        return (
            tile_arrays[0].copy(),
            [(y0, x0)],
            {
                "accepted_edges": 0,
                "rejected_edges": 0,
                "canvas_origin": [y0, x0],
                "confidence": 1.0,
                "rms_residual": 0.0,
                "connected_components": 1,
                "fallback_to_nominal": False,
            },
        )

    accepted: list[tuple[int, int, int, int, float, float]] = []
    rejected_edges = 0
    for i in range(n):
        yi, xi = nom_origins[i]
        for j in range(i + 1, n):
            yj, xj = nom_origins[j]
            dy0, dx0 = yj - yi, xj - xi
            if not _is_cardinal_neighbor(dy0, dx0, h, w):
                continue
            match = _register_pair(tile_arrays[i], tile_arrays[j], dy0, dx0, shift)
            if match is None:
                rejected_edges += 1
            else:
                sy, sx, weight, score = match
                accepted.append((i, j, sy, sx, weight, score))

    delta_y, delta_x, n_comp, main_count, rms_residual = _solve_offsets(n, accepted)
    refined_origins = [
        (int(nom_origins[k][0] + round(delta_y[k])), int(nom_origins[k][1] + round(delta_x[k])))
        for k in range(n)
    ]
    canvas, canvas_origin = _feather_blend(tile_arrays, refined_origins)

    accepted_edges = len(accepted)
    total_edges = accepted_edges + rejected_edges
    if accepted_edges == 0 or total_edges == 0:
        confidence = 0.0
    else:
        edge_ratio = accepted_edges / total_edges
        conn_ratio = main_count / n
        mean_score = sum(e[5] for e in accepted) / accepted_edges
        resid_factor = 1.0 / (1.0 + rms_residual)
        confidence = float(np.clip(edge_ratio * conn_ratio * mean_score * resid_factor, 0.0, 1.0))

    diagnostics: dict[str, object] = {
        "accepted_edges": int(accepted_edges),
        "rejected_edges": int(rejected_edges),
        "canvas_origin": canvas_origin,
        "confidence": confidence,
        "rms_residual": rms_residual,
        "connected_components": n_comp,
        "fallback_to_nominal": bool(accepted_edges == 0),
    }
    return canvas, refined_origins, diagnostics
