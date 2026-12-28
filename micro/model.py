"""A small binary U-Net trained on random crops, evaluated on full frames."""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = block(1, 8), block(8, 16), block(16, 32)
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


def loss(logits, target):
    probs = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (probs * target).sum(axes) + 1) / ((probs + target).sum(axes) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


def minibatch(data, ids, rng, size=128):
    crops = []
    for index in ids:
        image, mask = data[index]
        y, x = (rng.integers(0, n - size + 1) for n in image.shape)
        pair = np.stack([a[y : y + size, x : x + size] for a in (image, mask)])
        if rng.random() < 0.5:
            pair = pair[:, :, ::-1]
        if rng.random() < 0.5:
            pair = pair[:, ::-1]
        crops.append(np.rot90(pair, rng.integers(4), axes=(1, 2)))
    batch = torch.from_numpy(np.stack(crops)).float()
    return batch[:, :1].contiguous(), batch[:, 1:]


@torch.inference_mode()
def predict(net, image):
    x = torch.from_numpy(normalize(image))[None, None]
    return net(x).sigmoid()[0, 0].numpy()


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


def train(rows, out, epochs=16, seed=2027):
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
    data = [(normalize(im), mask) for _, im, mask in load(train_rows)]
    val = [(im, mask.astype(bool)) for _, im, mask in load(val_rows)]
    net = UNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    best = -1.0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7)
    with (out / "history.csv").open("w", newline="") as fh:
        log = csv.writer(fh)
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
                p = predict(net, image)
                scores.append([score(p >= t, truth)[0] for t in thresholds])
            means = np.mean(scores, axis=0)
            threshold = thresholds[int(means.argmax())]
            dice = float(means.max())
            if dice > best:
                best = dice
                torch.save(
                    {
                        "model": net.state_dict(),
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
    return best


def restore(path):
    torch.set_num_threads(4)
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = UNet().to(memory_format=torch.channels_last)
    model.load_state_dict(state.pop("model"))
    return model.eval(), state
