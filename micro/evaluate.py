"""Evaluation and offline visual review of binary microstructure masks."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .counting import Rule, components, matched_regions, region_f1, screen
from .dataset import load
from .measure import measure
from .model import predict, restore, score
from .mosaic import stitch


def save_csv(path, rows, keys=None):
    if not rows and keys is None:
        raise ValueError("Need a header for an empty table")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys or rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def partition_guard(rows, info):
    if info["summary"]["cross_split_duplicate_alerts_A"] or info["summary"]["new_shared_A"]:
        raise ValueError("Review duplicate or specimen overlap before benchmarking")
    for part in ("train", "val", "test"):
        if not any(r.split == part for r in rows):
            raise ValueError(f"Missing partition: {part}")


def baseline(image, method):
    if method == "otsu":
        return image > threshold_otsu(image)
    # Subtract a local estimate of background illumination before thresholding.
    smooth = ndi.gaussian_filter(image, 0.8)
    residual = smooth - ndi.gaussian_filter(image, 10)
    return residual > threshold_otsu(residual)


def segment(net, image, state, pixel_um=None):
    p = predict(net, image, flips=state.get("flips", False))
    mask = p >= state["threshold"]
    labels, _ = components(mask)
    metrics = measure(labels, pixel_um)
    # A review priority, not a calibrated probability of model error.
    metrics["uncertainty"] = float((4 * p * (1 - p)).mean())
    rule = state.get("count_rule")
    counted = screen(p, Rule(**rule)) if rule else labels
    metrics["screened_count"] = int(counted.max())
    return mask, metrics, counted


def count_overlay(raw, counted):
    """Place one dot per retained region, inside its outline even for concave shapes."""
    view = np.stack([raw] * 3, axis=-1)
    mask = counted > 0
    view[ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)] = [20, 184, 166]
    dots = np.zeros_like(mask)
    for index, box in enumerate(ndi.find_objects(counted), start=1):
        if box is None:
            continue
        y, x = np.nonzero(counted[box] == index)
        closest = ((y - y.mean()) ** 2 + (x - x.mean()) ** 2).argmin()
        dots[box][y[closest], x[closest]] = True
    view[ndi.binary_dilation(dots)] = [255, 214, 55]
    return view


def render_views(image, mask, truth=None, counted=None):
    raw = np.rint(image * 255).astype("uint8")
    pred = np.stack([raw] * 3, axis=-1)
    pred[ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)] = [20, 184, 166]
    views = dict(raw=raw, pred=pred)
    if counted is not None:
        views["counted"] = count_overlay(raw, counted)
    if truth is not None:
        errors = np.stack([raw] * 3, axis=-1)
        errors[mask & ~truth] = [220, 91, 76]
        errors[truth & ~mask] = [245, 174, 36]
        views.update(truth=truth.astype("uint8") * 255, errors=errors)
    return views


def save_views(folder, key, image, mask, truth=None, counted=None):
    paths = {}
    for view, arr in render_views(image, mask, truth, counted).items():
        name = f"{key}-{view}.png"
        Image.fromarray(arr).save(folder / name, compress_level=2)
        paths[view] = name
    return paths


def write_report(folder, samples, summary):
    template = Path(__file__).with_name("report.html").read_text()
    data = json.dumps(
        dict(model="U-Net · UHCS A", samples=samples, summary=summary), allow_nan=False
    ).replace("<", r"\u003c")
    (folder / "index.html").write_text(template.replace("__REPORT_JSON__", data))


def registration_trial(image, seed):
    """Replay a jittered raster acquisition. These are controlled crops, not stage data."""
    rng = np.random.default_rng(seed)
    true = np.array([(y, x) for y in (0, 144, 288) for x in (0, 192, 384)])
    nominal = true + rng.integers(-3, 4, size=true.shape)
    nominal[0] = true[0]
    tiles = [
        np.clip(
            image[y : y + 192, x : x + 256]
            + rng.normal(0, 0.015)
            + rng.normal(0, 0.01, (192, 256)),
            0,
            1,
        ).astype("float32")
        for y, x in true
    ]
    _, refined, diag = stitch(tiles, nominal.tolist(), max_shift=8)

    def error(x):
        return float(np.linalg.norm(x - true, axis=1)[1:].mean())

    return {
        "nominal_px": error(nominal),
        "refined_px": error(np.asarray(refined)),
        "accepted": diag["accepted_edges"],
        "rejected": diag["rejected_edges"],
        "confidence": diag["confidence"],
    }


def frozen_comparison(results):
    """Compare only like-for-like images, specimens and annotation targets."""
    path = Path(__file__).resolve().parents[1] / "benchmarks/v1/test.csv"
    if not path.is_file():
        return {}
    with path.open() as fh:
        original = {row["id"]: row for row in csv.DictReader(fh)}
    if set(original) != {row["id"] for row in results}:
        return {}
    errors = []
    for row in results:
        old = original[row["id"]]
        if old["group"] != row["group"] or int(old["reference_count"]) != row["reference_count"]:
            return {}
        errors.append(abs(int(old["screened_count"]) - row["reference_count"]))
    return {
        "baseline_count_mae": float(np.mean(errors)),
        "baseline_model_dice": float(np.mean([float(r["dice"]) for r in original.values()])),
    }


def evaluate(rows, info, out):
    partition_guard(rows, info)
    model, state = restore(out / "model.pt")
    for part in ("train", "val"):
        if state[part + "_ids"] != [r.id for r in rows if r.split == part]:
            raise ValueError("Checkpoint and dataset splits differ")
    folder = out / "review"
    folder.mkdir(exist_ok=True, parents=True)
    baselines = ("otsu", "local")
    val = [(im, m.astype(bool)) for _, im, m in load(r for r in rows if r.split == "val")]
    val_scores = {
        b: float(np.mean([score(baseline(im, b), m)[0] for im, m in val])) for b in baselines
    }
    chosen = max(val_scores, key=val_scores.get)
    if "count_rule" not in state:
        raise ValueError("Use a calibrated checkpoint. Run python -m micro train first.")
    test_rows = [r for r in rows if r.split == "test"]
    results, samples, trials = [], [], []
    for row, image, mask in load(test_rows):
        truth = mask.astype(bool)
        pred, measures, counted = segment(model, image, state)
        dice, iou = score(pred, truth)
        base = {b + "_dice": score(baseline(image, b), truth)[0] for b in baselines}
        reference, reference_count = components(truth)
        hits = int(matched_regions(counted, reference).sum())
        measures.pop("particles")
        measures["cutoff_px"] = state["count_rule"]["area"]
        measures["count_error"] = measures["screened_count"] - reference_count
        measures["matched"] = hits
        measures["unmatched_prediction"] = measures["screened_count"] - hits
        measures["unmatched_reference"] = reference_count - hits
        measures["region_f1"] = region_f1(hits, measures["screened_count"], reference_count)
        raw_hits = int(matched_regions(components(pred)[0], reference).sum())
        measures["raw_region_f1"] = region_f1(raw_hits, measures["count"], reference_count)
        record = dict(
            id=row.id,
            group=f"Specimen {row.specimen}",
            dice=dice,
            iou=iou,
            reference_area=float(truth.mean()),
            reference_count=reference_count,
            **base,
            **measures,
        )
        results.append(record)
        samples.append(
            dict(
                **record,
                flags=info["images"][row.id]["flags"],
                **save_views(folder, row.id, image, pred, truth, counted),
            )
        )
        trials.append(dict(id=row.id, **registration_trial(image, 2027 + len(trials))))

    def avg(k):
        return float(np.mean([r[k] for r in results]))

    groups = {r["group"] for r in results}
    group_scores = {
        g: float(np.mean([r["dice"] for r in results if r["group"] == g])) for g in sorted(groups)
    }
    summary = dict(
        n=len(results),
        groups=len(groups),
        dice=avg("dice"),
        iou=avg("iou"),
        by_specimen=group_scores,
        specimen_macro_dice=float(np.mean(list(group_scores.values()))),
        baseline=chosen,
        baseline_dice=avg(chosen + "_dice"),
        otsu_dice=avg("otsu_dice"),
        local_dice=avg("local_dice"),
        epoch=state["epoch"],
        threshold=state["threshold"],
        val_dice=state["val_dice"],
        baseline_validation=val_scores,
        area_mae=float(np.mean([abs(r["area_fraction"] - r["reference_area"]) for r in results])),
        region_count_mae=float(
            np.mean([abs(r["count"] - r["reference_count"]) for r in results])
        ),
        count_cutoff_px=state["count_rule"]["area"],
        count_rule=state["count_rule"],
        validation_count_mae=state["val_count_mae"],
        validation_region_f1=state["val_region_f1"],
        single_view_val_dice=state["single_view_val_dice"],
        flips=state["flips"],
        region_f1=avg("region_f1"),
        raw_region_f1=avg("raw_region_f1"),
        **frozen_comparison(results),
        screened_count_mae=float(
            np.mean([abs(r["screened_count"] - r["reference_count"]) for r in results])
        ),
        registration={
            k: float(np.mean([r[k] for r in trials])) for k in ("nominal_px", "refined_px")
        },
    )
    save_csv(out / "test.csv", results)
    save_csv(out / "registration.csv", trials)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_report(folder, samples, summary)
    return summary
