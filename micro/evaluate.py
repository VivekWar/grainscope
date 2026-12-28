"""Evaluation and offline visual review of binary microstructure masks."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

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


def segment(net, image, threshold, pixel_um=None):
    p = predict(net, image)
    mask = p >= threshold
    labels, _ = ndi.label(mask, structure=np.ones((3, 3), np.uint8))
    metrics = measure(labels, pixel_um)
    # A review priority, not a calibrated probability of model error.
    metrics["uncertainty"] = float((4 * p * (1 - p)).mean())
    return mask, metrics


def save_views(folder, key, image, mask, truth=None):
    raw = np.rint(image * 255).astype("uint8")
    pred = np.stack([raw] * 3, axis=-1)
    pred[ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)] = [20, 184, 166]
    views = dict(raw=raw, pred=pred)
    if truth is not None:
        errors = np.stack([raw] * 3, axis=-1)
        errors[mask & ~truth] = [220, 91, 76]
        errors[truth & ~mask] = [245, 174, 36]
        views.update(truth=truth.astype("uint8") * 255, errors=errors)
    paths = {}
    for view, arr in views.items():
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


def select_area_cutoff(model, threshold, val):
    """Secondary count-only experiment. Never change the pixel prediction."""
    cutoffs = (1, 2, 4, 8, 16, 32, 64)
    errors = {c: [] for c in cutoffs}
    for image, target in val:
        mask = predict(model, image) >= threshold
        labels, _ = ndi.label(mask, structure=np.ones((3, 3), np.uint8))
        _, ref_count = ndi.label(target, structure=np.ones((3, 3), np.uint8))
        areas = np.bincount(labels.ravel())[1:]
        for c in cutoffs:
            errors[c].append(abs(int(np.count_nonzero(areas >= c)) - ref_count))
    means = {k: float(np.mean(v)) for k, v in errors.items()}
    return min(means, key=means.get), means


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
    cutoff, val_mae = select_area_cutoff(model, state["threshold"], val)
    test_rows = [r for r in rows if r.split == "test"]
    results, samples, trials = [], [], []
    for row, image, mask in load(test_rows):
        truth = mask.astype(bool)
        pred, measures = segment(model, image, state["threshold"])
        dice, iou = score(pred, truth)
        base = {b + "_dice": score(baseline(image, b), truth)[0] for b in baselines}
        reference_count = ndi.label(truth, structure=np.ones((3, 3), np.uint8))[1]
        particles = measures.pop("particles")
        measures["screened_count"] = sum(p["area_px"] >= cutoff for p in particles)
        measures["cutoff_px"] = cutoff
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
                **save_views(folder, row.id, image, pred, truth),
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
        count_cutoff_px=cutoff,
        validation_count_mae=val_mae,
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
