"""A small binary U-Net trained on random crops, evaluated on full frames."""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torch import nn
from torch.nn import functional as F

from .counting import tune_counts
from .dataset import load


def block(ch_in, ch_out):
    return nn.Sequential(
        nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False),
        nn.GroupNorm(4, ch_out),
        nn.SiLU(),
        nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False),
        nn.GroupNorm(4, ch_out),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.channels = channels
        self.enc1, self.enc2, self.enc3 = block(channels, 8), block(8, 16), block(16, 32)
        self.bridge = block(32, 64)
        self.dec3, self.dec2, self.dec1 = block(96, 32), block(48, 16), block(24, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        one = self.enc1(x)
        two = self.enc2(F.max_pool2d(one, 2))
        three = self.enc3(F.max_pool2d(two, 2))
        x = self.bridge(F.max_pool2d(three, 2))
        for layer, skip in ((self.dec3, three), (self.dec2, two), (self.dec1, one)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat((x, skip), dim=1))
        return self.head(x)


def normalize(image):
    return ((image - image.mean()) / max(float(image.std()), 0.02)).clip(-4, 4)


def features(image, channels=3):
    """Keep frame intensity and expose shading-corrected texture at two scales."""
    frame = normalize(np.asarray(image, dtype=np.float32))
    if channels == 1:
        return frame[None]
    if channels != 3:
        raise ValueError("Expected one or three input channels")
    # Compute these before cropping, so tile edges do not become image features.
    detail = ndi.gaussian_filter(frame, 0.7)
    fine = normalize(detail - ndi.gaussian_filter(frame, 3))
    background = ndi.uniform_filter(frame, 49)
    variance = ndi.uniform_filter(frame**2, 49) - background**2
    contrast = (detail - background) / np.sqrt(np.maximum(variance, 0) + 0.04)
    return np.stack([frame, fine, contrast.clip(-4, 4)])


def loss(logits, target):
    probs = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (probs * target).sum(axes) + 1) / ((probs + target).sum(axes) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


def minibatch(data, ids, rng, size=128):
    crops = []
    for index in ids:
        image, mask = data[index]
        y, x = (rng.integers(0, n - size + 1) for n in mask.shape)
        channels = image[None] if image.ndim == 2 else image
        cut = np.s_[:, y : y + size, x : x + size]
        pair = np.concatenate((channels[cut], mask[None][cut]))
        if rng.random() < 0.5:
            pair = pair[:, :, ::-1]
        if rng.random() < 0.5:
            pair = pair[:, ::-1]
        crops.append(np.rot90(pair, rng.integers(4), axes=(1, 2)))
    batch = torch.from_numpy(np.stack(crops)).float()
    return batch[:, :-1].contiguous(), batch[:, -1:]


@torch.inference_mode()
def predict(net, image, *, flips=False):
    """Average registered probabilities, undoing each flip before aggregation."""
    planes = features(image, net.channels)
    first = forward_frame(net, planes)
    if not flips:
        return first
    views = [first]
    for axes in ((0,), (1,), (0, 1)):
        reflected = np.flip(planes, tuple(i + 1 for i in axes)).copy()
        views.append(np.flip(forward_frame(net, reflected), axes))
    return np.mean(views, axis=0)


@torch.inference_mode()
def forward_frame(net, channels):
    x = torch.from_numpy(channels)[None]
    h, w = x.shape[-2:]
    if net.channels == 3:
        # Keep the decoder on a consistent 8-pixel lattice for odd-sized inputs.
        x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
    return net(x).sigmoid()[0, 0, :h, :w].numpy()


def score(pred, truth):
    """Return Dice and IoU for binary arrays. Two empty masks agree."""
    a, b = np.asarray(pred, bool), np.asarray(truth, bool)
    if a.shape != b.shape:
        raise ValueError("Mask shapes differ")
    intersection = np.count_nonzero(a & b)
    total = np.count_nonzero(a) + np.count_nonzero(b)
    return (
        (2 * intersection / total, intersection / (total - intersection)) if total else (1.0, 1.0)
    )


def train(rows, out, epochs=32, seed=2027):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    train_rows = [r for r in rows if r.split == "train"]
    val_rows = [r for r in rows if r.split == "val"]
    if (
        not train_rows
        or not val_rows
        or {r.specimen for r in train_rows} & {r.specimen for r in val_rows}
    ):
        raise ValueError("Need nonempty, specimen-disjoint training and validation sets")
    data = [(features(im), mask) for _, im, mask in load(train_rows)]
    val = [(features(im), mask.astype(bool)) for _, im, mask in load(val_rows)]
    net = UNet(channels=3).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    best = -1.0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7)
    with (out / "history.csv").open("w", newline="") as fh:
        log = csv.writer(fh, lineterminator="\n")
        log.writerow(["epoch", "loss", "val_dice", "threshold"])
        for epoch in range(1, epochs + 1):
            start = time.monotonic()
            net.train()
            losses = []
            indices = rng.permutation(np.repeat(np.arange(len(data)), 2))
            for i in range(0, len(indices), 8):
                x, y = minibatch(data, indices[i : i + 8], rng)
                optimizer.zero_grad(set_to_none=True)
                objective = loss(net(x.contiguous(memory_format=torch.channels_last)), y)
                objective.backward()
                optimizer.step()
                losses.append(objective.item())
            scheduler.step()
            net.eval()
            scores = []
            for image, truth in val:
                p = forward_frame(net, image)
                scores.append([score(p >= t, truth)[0] for t in thresholds])
            means = np.mean(scores, axis=0)
            threshold = thresholds[int(means.argmax())]
            dice = float(means.max())
            if dice > best:
                best = dice
                torch.save(
                    {
                        "model": net.state_dict(),
                        "channels": net.channels,
                        "threshold": threshold,
                        "epoch": epoch,
                        "seed": seed,
                        "val_dice": dice,
                        "train_ids": [r.id for r in train_rows],
                        "val_ids": [r.id for r in val_rows],
                    },
                    out / "model.pt",
                )
            log.writerow([epoch, round(float(np.mean(losses)), 6), round(dice, 6), threshold])
            fh.flush()
            print(
                f"Epoch {epoch}/{epochs} · validation Dice {dice:.4f} · {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return calibrate(out, val_rows)["val_dice"]


def calibrate(out, val_rows):
    """Freeze inference settings in the checkpoint before opening any test masks."""
    path = Path(out) / "model.pt"
    net, state = restore(path)
    if [r.id for r in val_rows] != state["val_ids"] or any(r.split != "val" for r in val_rows):
        raise ValueError("Calibration requires the checkpoint's validation partition")
    threshold = state["threshold"]
    val = [(predict(net, im, flips=True), mask.astype(bool)) for _, im, mask in load(val_rows)]
    chosen, grid = tune_counts(val, threshold)
    state.update(
        flips=True,
        single_view_val_dice=state.get("single_view_val_dice", state["val_dice"]),
        val_dice=float(np.mean([score(p >= threshold, truth)[0] for p, truth in val])),
        count_rule={k: chosen[k] for k in ("low", "peak", "area")},
        val_count_mae=chosen["mae"],
        val_region_f1=chosen["f1"],
    )
    with (path.parent / "calibration.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=grid[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(grid)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=net.state_dict(), **state), tmp)
    tmp.replace(path)
    return state


def restore(path):
    torch.set_num_threads(4)
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = UNet(state.get("channels", 1)).to(memory_format=torch.channels_last)
    model.load_state_dict(state.pop("model"))
    return model.eval(), state
