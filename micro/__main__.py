"""GrainScope command line."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import catalog, inspect, prepare
from .evaluate import evaluate, partition_guard, save_csv, save_views, segment
from .model import restore, train
from .quality import audit


def analyze(path, checkpoint, folder, pixel_um):
    with Image.open(path) as source:
        if source.mode not in ("L", "RGB", "RGBA"):
            raise ValueError("Supply an 8-bit grayscale or RGB image")
        image = np.asarray(source.convert("L"), dtype=np.float32) / 255
    if min(image.shape) < 16:
        raise ValueError("Both sides must be at least 16 pixels")
    qc = audit({"input": image}, {"input": "new"}, {"input": "new"})["images"]["input"]
    if "flat" in qc["flags"]:
        raise ValueError("Flat frame. No meaningful segmentation is possible.")
    net, state = restore(checkpoint)
    mask, metrics = segment(net, image, state["threshold"], pixel_um)
    particles = metrics.pop("particles")
    folder.mkdir(exist_ok=True, parents=True)
    Image.fromarray(mask.astype("uint8") * 255).save(folder / "mask.png")
    save_views(folder, "image", image, mask)
    save_csv(
        folder / "regions.csv",
        particles,
        ["id", "area_px", "x", "y", "border", "diameter_px", "diameter_um"],
    )
    metrics.update(pixel_um=pixel_um, quality=qc, threshold=state["threshold"])
    (folder / "measurements.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    cmd = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "audit", "benchmark"):
        cmd.add_parser(name)
    for name in ("train", "demo"):
        sub = cmd.add_parser(name)
        sub.add_argument("--epochs", type=int, default=16)
    sub = cmd.add_parser("analyze")
    sub.add_argument("image", type=Path)
    sub.add_argument("--pixel-um", type=float)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.cmd == "analyze":
        report = analyze(
            args.image, out / "model.pt", out / "analysis" / args.image.stem, args.pixel_um
        )
        print(json.dumps(report, indent=2))
        return
    if args.cmd in ("fetch", "demo"):
        prepare(download=True)
        if args.cmd == "fetch":
            return
    rows = catalog()
    info = inspect(rows)
    (out / "audit.json").write_text(json.dumps(info, allow_nan=False) + "\n")
    print(json.dumps(info["summary"], indent=2))
    if args.cmd == "audit":
        return
    partition_guard(rows, info)
    if args.cmd in ("train", "demo"):
        if args.epochs < 1:
            parser.error("epochs must be positive")
        train(rows, out, epochs=args.epochs)
    if args.cmd in ("benchmark", "demo"):
        print(json.dumps(evaluate(rows, info, out), indent=2))
        print((out / "review" / "index.html").resolve())


if __name__ == "__main__":
    main()
