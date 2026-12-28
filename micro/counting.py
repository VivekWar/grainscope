"""Connected-region measurements. All selection takes place on validation images."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi


def components(mask):
    return ndi.label(mask, structure=np.ones((3, 3), np.uint8))


@dataclass(frozen=True)
class Rule:
    low: float
    peak: float
    area: int

    def __post_init__(self):
        if not 0 <= self.low <= self.peak <= 1 or self.area < 1:
            raise ValueError("Invalid region screening parameters")

    def select(self, areas, peaks):
        return (areas >= self.area) & (peaks >= self.peak)


def candidates(probability, low):
    """Find regions at a low threshold and the strongest pixel in each region."""
    labels, n = components(probability >= low)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    peaks = np.zeros(n + 1)
    inside = labels > 0
    np.maximum.at(peaks, labels[inside], probability[inside])
    return labels, areas[1:], peaks[1:]


def screen(probability, rule):
    labels, areas, peaks = candidates(probability, rule.low)
    keep = rule.select(areas, peaks)
    # Compact consecutive IDs make mask pixels, CSV rows and counts agree.
    remap = np.r_[0, np.cumsum(keep) * keep].astype(np.int32)
    return remap[labels]


def matched_regions(labels, reference):
    """Which predictions match an 8-connected reference region at IoU > 0.5?

    Strict majority makes matches one-to-one for disjoint partitions. Count
    observed pairs only, avoiding a dense predicted-by-reference allocation.
    Both maps contain consecutive positive labels, with zero as background.
    """
    if labels.shape != reference.shape:
        raise ValueError("Label maps must have the same shape")
    pred_size = np.bincount(labels.ravel())
    true_size = np.bincount(reference.ravel())
    matched = np.zeros(len(pred_size), dtype=bool)
    overlap = (labels > 0) & (reference > 0)
    keys = labels[overlap].astype(np.int64) * len(true_size) + reference[overlap]
    pairs, hits = np.unique(keys, return_counts=True)
    i, j = np.divmod(pairs, len(true_size))
    union = pred_size[i] + true_size[j] - hits
    matched[i[2 * hits > union]] = True
    return matched[1:]


def region_f1(hits, predicted, actual):
    return 2 * hits / (predicted + actual) if predicted + actual else 1.0


def tune_counts(validation, threshold):
    """Prefer accurate locations among rules within 5% of the best count MAE."""
    lows = sorted({0.2, float(threshold), 0.6})
    grid = [
        Rule(low, peak, area)
        for low in lows
        for peak in sorted({low, 0.5, 0.75, 0.9})
        if peak >= low
        for area in (1, 8, 16, 24, 32, 48, 64)
    ]
    scores = {rule: [] for rule in grid}
    for probability, target in validation:
        ref, actual = components(target)
        for low in lows:
            labels, areas, peaks = candidates(probability, low)
            matched = matched_regions(labels, ref)
            for rule in grid:
                if rule.low != low:
                    continue
                keep = rule.select(areas, peaks)
                predicted = np.count_nonzero(keep)
                hits = np.count_nonzero(matched & keep)
                scores[rule].append((abs(predicted - actual), region_f1(hits, predicted, actual)))
    if not scores[grid[0]]:
        raise ValueError("Validation data required")
    table = []
    for rule, values in scores.items():
        mae, f1 = np.mean(values, axis=0)
        table.append(dict(**asdict(rule), mae=float(mae), f1=float(f1)))
    limit = 1.05 * min(row["mae"] for row in table)
    chosen = max((r for r in table if r["mae"] <= limit), key=lambda r: (r["f1"], -r["mae"]))
    return chosen, table
