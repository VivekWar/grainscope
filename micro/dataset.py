"""Pinned UHCS data and specimen-level partitions. No untrusted archive extraction."""

import hashlib
import random
import re
import sqlite3
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .quality import audit

DATA = Path("data")
FILES = {
    "UHCS.zip": (
        "https://zenodo.org/api/records/24402746/files/UHCS.zip/content",
        "b044a6fc0112e5a0d263cd88779b86fb28307cb1f56839ebaf06d3a459766b2f",
    ),
    "metadata.sqlite": (
        "https://raw.githubusercontent.com/bdecost/uhcs-segment/7aea6f37f5246bb2570e0300f224db7f186a5fc3/data/microstructures.sqlite",
        "3268b98318ac5020e942c60094932d3f5d638e8a9806e6402802f7af1ae2dd4a",
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {path}. Check the data source.")


def prepare(download=False):
    DATA.mkdir(exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = DATA / name
        if not path.exists() and download:
            tmp = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--max-time",
                    "900",
                    "--retry",
                    "2",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            verify(tmp, sha)
            tmp.replace(path)
        verify(path, sha)


@dataclass(frozen=True)
class Frame:
    id: str
    member: str
    original: str
    specimen: int | None
    split: str


def partitions(groups, seed=2027):
    ids = sorted(set(groups) - {None})
    random.Random(seed).shuffle(ids)
    n = len(ids)
    return {
        s: "test" if i < round(0.2 * n) else "val" if i < round(0.37 * n) else "train"
        for i, s in enumerate(ids)
    }


def catalog():
    prepare()
    conn = sqlite3.connect(f"file:{DATA}/metadata.sqlite?immutable=1&mode=ro", uri=True)
    try:
        specimen = dict(conn.execute("SELECT micrograph_id, sample_key FROM micrograph"))
    finally:
        conn.close()
    rows = {}
    with ZipFile(DATA / "UHCS.zip") as z:
        paths = set(z.namelist())
        for name in sorted(paths):
            m = re.fullmatch(
                r"UHCS/(train|val|test)/images/([ABCD]_micrograph(\d+))\.(png|tif)", name
            )
            if not m:
                continue
            part, key, index, _ = m.groups()
            if key in rows or name.replace("/images/", "/masks/") not in paths:
                raise ValueError(f"Duplicate ID or missing label for {key}")
            rows[key] = (name, part, specimen[int(index)])
    if len(rows) != 550:
        raise ValueError("Incomplete UHCS archive")
    # Only subset A is the particle task. Keep other mask schemes for the audit.
    fold = partitions(group for key, (_, _, group) in rows.items() if key.startswith("A_"))
    return [
        Frame(
            key,
            name,
            part,
            group,
            fold.get(group, "unknown") if key.startswith("A_") else "other",
        )
        for key, (name, part, group) in rows.items()
    ]


def read(z, row, mask=False):
    member = row.member.replace("/images/", "/masks/") if mask else row.member
    with Image.open(BytesIO(z.read(member))) as im:
        if mask:
            return np.asarray(im).copy()
        return np.asarray(im.convert("L"), dtype=np.float32) / 255


def load(rows):
    with ZipFile(DATA / "UHCS.zip") as z:
        for row in rows:
            image, mask = read(z, row), read(z, row, True)
            if mask.shape != image.shape:
                raise ValueError(f"Mismatched image and mask for {row.id}")
            yield row, image, (mask == 1).astype(np.float32)


def overlap(rows, attr):
    groups = {}
    for r in rows:
        if r.specimen is not None:
            groups.setdefault(r.specimen, set()).add(getattr(r, attr))
    return sorted(k for k, v in groups.items() if len(v) > 1)


def inspect(rows):
    with ZipFile(DATA / "UHCS.zip") as z:
        images = {r.id: read(z, r) for r in rows}
    original = {r.id: r.original for r in rows}
    groups = {r.id: str(r.specimen) if r.specimen is not None else r.id for r in rows}
    result = audit(images, original, groups)
    active = [r for r in rows if r.split in {"train", "val", "test"}]
    membership = {r.id: r.split for r in active}
    collisions = [
        pair
        for pair in result["duplicates"] + result["near_duplicates"]
        if all(key in membership for key in pair) and membership[pair[0]] != membership[pair[1]]
    ]
    result["summary"] = {
        "total": len(rows),
        "missing_specimen": sum(r.specimen is None for r in rows),
        "original_shared_specimens": overlap(rows, "original"),
        "original_shared_A": overlap(active, "original"),
        "new_shared_A": overlap(active, "split"),
        "cross_split_duplicate_alerts_A": collisions,
        "splits": dict(Counter(r.split for r in rows)),
        "specimens": {
            part: len({r.specimen for r in active if r.split == part})
            for part in ("train", "val", "test")
        },
    }
    result["frames"] = [asdict(r) for r in rows]
    return result
