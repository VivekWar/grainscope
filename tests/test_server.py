import base64
import csv
import json
from http.client import HTTPConnection
from io import BytesIO, StringIO
from threading import Thread

import numpy as np
import pytest
import torch
from PIL import Image

from micro.dataset import Frame
from micro.evaluate import write_report
from micro.model import UNet, restore, train
from micro.server import create_server, preview


def png(pixels):
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def server(tmp_path):
    torch.manual_seed(7)
    model = UNet(3)
    state = dict(
        channels=3,
        model=model.state_dict(),
        flips=True,
        threshold=0.4,
        count_rule=dict(low=0.2, peak=0.75, area=24),
    )
    torch.save(state, tmp_path / "model.pt")
    folder = tmp_path / "review"
    folder.mkdir()
    write_report(folder, [], {})
    with create_server(tmp_path, 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.03,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def request(server, method="POST", path="/analyze", data=b"bad image", **headers):
    conn = HTTPConnection(*server.server_address, timeout=8)
    values = {
        "Origin": "http://127.0.0.1:" + str(server.server_port),
        "Content-Type": "application/octet-stream",
        **headers,
    }
    try:
        conn.request(method, path, data if method == "POST" else None, values)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_live_report_and_upload(server, tmp_path):
    status, page = request(server, "GET", "/")
    assert status == 200 and b'id="lab-file"' in page
    assert b'id="lab-file"' not in (tmp_path / "review" / "index.html").read_bytes()
    before = list(tmp_path.rglob("*"))
    pixels = np.random.default_rng(9).integers(0, 255, (73, 91), dtype=np.uint8)
    status, body = request(server, data=png(pixels))
    assert status == 200
    data = json.loads(body)
    assert list(tmp_path.rglob("*")) == before
    metrics = data["metrics"]
    assert len(list(csv.DictReader(StringIO(data["regions"])))) == metrics["screened_count"]
    assert set(data["images"]) == {"raw", "mask", "pred", "counted"}
    raw = base64.b64decode(data["images"]["raw"].split(",")[1])
    assert np.array_equal(np.asarray(Image.open(BytesIO(raw))), pixels)


def test_reject_invalid_inputs(server):
    assert request(server)[0] == 400
    assert request(server, data=b"")[0] == 413
    assert request(server, **{"Content-Type": "text/plain"})[0] == 415
    status, body = request(server, data=png(np.zeros((40, 40), dtype=np.uint8)))
    assert status == 400 and b"Flat frame" in body
    with server.busy:
        assert request(server)[0] == 429


@pytest.mark.parametrize(
    ("shape", "message"),
    [((15, 40), "at least"), ((5000, 30), "4096"), ((1500, 1500), "2 megapixels")],
)
def test_limit_dimensions_before_inference(shape, message):
    with pytest.raises(ValueError, match=message):
        preview(png(np.zeros(shape, dtype=np.uint8)), None, None)


def test_local_access_only(server):
    assert server.server_address[0] == "127.0.0.1"
    assert request(server, Origin="https://example.org")[0] == 403
    assert request(server, Host="example.org")[0] == 403
    assert request(server, "GET", "/../model.pt")[0] == 404
    assert request(server, "GET", "/")[0] == 200


def test_end_to_end_training_freezes_validation_only(tmp_path, monkeypatch):
    rows = [
        Frame("a", "", "train", 1, "train"),
        Frame("b", "", "val", 2, "val"),
        Frame("c", "", "test", 3, "test"),
    ]
    x = np.random.default_rng(7).random((128, 131), dtype=np.float32)

    def load_examples(partition):
        for row in partition:
            assert row.split != "test"
            yield row, x, (x > 0.75).astype("float32")

    monkeypatch.setattr("micro.model.load", load_examples)
    result = train(rows, tmp_path, epochs=1)
    _, state = restore(tmp_path / "model.pt")
    assert state["train_ids"] == ["a"] and state["val_ids"] == ["b"]
    assert state["val_dice"] == result and state["flips"]
    assert state["count_rule"]["area"] >= 1 and (tmp_path / "calibration.csv").exists()
