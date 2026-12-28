import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from micro.dataset import Frame, catalog, load, overlap, partitions, verify
from micro.evaluate import partition_guard, save_views, write_report
from micro.model import UNet, loss, minibatch, normalize, predict, score


def test_split_by_specimen_and_independent_of_order():
    samples = list(range(29)) + [5, 5, None]
    folds = partitions(samples)
    assert partitions(reversed(samples)) == folds
    assert None not in folds
    assert set(folds.values()) == {"train", "val", "test"}
    rows = [
        Frame(str(i), "", "test" if i == 1 else "train", k, folds[k])
        for i, k in enumerate([5, 5, 0, 7])
    ]
    assert overlap(rows, "split") == []
    assert overlap(rows, "original") == [5]


@pytest.mark.parametrize("key", ["new_shared_A", "cross_split_duplicate_alerts_A"])
def test_refuse_suspect_partitions(key):
    summary = {"new_shared_A": [], "cross_split_duplicate_alerts_A": []}
    summary[key] = [1]
    with pytest.raises(ValueError, match="overlap"):
        partition_guard([], {"summary": summary})


def test_bad_archive_stopped_before_parsing(tmp_path):
    data = tmp_path / "bad"
    data.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Unexpected"):
        verify(data, "0" * 64)


def test_binary_metrics():
    assert score([0, 0], [0, 0]) == (1, 1)
    assert score([1, 1, 0], [1, 0, 1]) == pytest.approx((0.5, 1 / 3))
    assert score([1, 1], [0, 0]) == (0, 0)
    with pytest.raises(ValueError):
        score([1], [1, 0])


def test_rotated_crops_stay_registered():
    mask = np.random.default_rng(11).integers(0, 2, (71, 77)).astype("float32")
    crops, targets = minibatch([(mask, mask)], [0] * 8, np.random.default_rng(7), size=32)
    assert torch.equal(crops, targets)


def test_odd_shapes_and_gradient():
    torch.set_num_threads(2)
    model = UNet()
    image = np.random.default_rng(7).random((47, 69), dtype=np.float32)
    pred = predict(model, image)
    assert pred.shape == image.shape
    assert np.isfinite(pred).all() and 0 <= pred.min() <= pred.max() <= 1
    assert np.isfinite(normalize(np.ones((5, 5)))).all()
    logits = model(torch.tensor(image)[None, None])
    loss(logits, torch.zeros_like(logits)).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_overlay_colors_and_html_escaping(tmp_path):
    raw = np.full((30, 30), 0.5, np.float32)
    truth = np.zeros_like(raw, dtype=bool)
    truth[1:5, 1:5] = True
    pred = np.flipud(truth)
    views = save_views(tmp_path, "field", raw, pred, truth)
    errors = np.asarray(Image.open(tmp_path / views["errors"]))
    assert tuple(errors[2, 2]) == (245, 174, 36)
    assert tuple(errors[-3, 2]) == (220, 91, 76)
    write_report(tmp_path, [{"id": "</script>"}], {})
    html = (tmp_path / "index.html").read_text()
    assert "__REPORT_JSON__" not in html
    payload = html.split('id="data">')[1].split("</script>")[0]
    assert json.loads(payload)["samples"][0]["id"] == "</script>"


@pytest.mark.skipif(not Path("data/UHCS.zip").exists(), reason="run python -m micro fetch first")
def test_real_specimen_partitions():
    rows = catalog()
    assert len(rows) == 550
    active = [r for r in rows if r.split in {"train", "val", "test"}]
    assert len(active) == 238
    assert not overlap(active, "split")
    assert len(overlap(active, "original")) == 22
    assert sum(r.specimen is None for r in rows) == 55
    _, im, target = next(load(active))
    assert im.shape == target.shape and im.ndim == 2
    assert 0 < target.mean() < 1
