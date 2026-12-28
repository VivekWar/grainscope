"""GrainScope command line."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .analysis import REGION_FIELDS, analyze_frame, read_frame
from .dataset import catalog, inspect, prepare
from .evaluate import evaluate, partition_guard, save_csv, save_views
from .model import restore, train


def analyze(path, checkpoint, folder, pixel_um):
    image = read_frame(path)
    mask, counted, metrics, raw, screened = analyze_frame(image, *restore(checkpoint), pixel_um)
    folder.mkdir(exist_ok=True, parents=True)
    Image.fromarray(mask.astype("uint8") * 255).save(folder / "mask.png")
    save_views(folder, "image", image, mask, counted=counted)
    np.save(folder / "counted-labels.npy", counted, allow_pickle=False)
    save_csv(folder / "regions.csv", raw, REGION_FIELDS)
    save_csv(folder / "counted-regions.csv", screened, REGION_FIELDS)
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
        sub.add_argument("--epochs", type=int, default=32)
    sub = cmd.add_parser("view")
    sub.add_argument("--port", type=int, default=8093)
    sub = cmd.add_parser("analyze")
    sub.add_argument("image", type=Path)
    sub.add_argument("--pixel-um", type=float)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.cmd == "view":
        from .server import serve

        serve(out, args.port)
        return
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
