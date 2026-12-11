import base64

import cv2
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from cdt.api import create_app
from cdt.config import load_yaml
from cdt.features_handcrafted import compute_image_features
from cdt.models_classic import make_pipeline
from cdt.predict import DISCLAIMER
from tests.synthetic import make_clock, make_page


@pytest.fixture(scope="module")
def api_client(tmp_path_factory, monkeypatch_module=None):
    d = tmp_path_factory.mktemp("api_model")
    pcfg = load_yaml("configs/preprocess.yaml")
    rows = [compute_image_features(make_clock(400, seed=s, hands=bool(s % 2)), 256, pcfg) for s in range(12)]
    X = pd.DataFrame(rows)
    y = np.array([s % 2 for s in range(12)])
    pipe = make_pipeline("lr").fit(X, y)
    joblib.dump({"pipeline": pipe, "columns": list(X.columns)}, d / "pipeline.joblib")
    (d / "meta.yaml").write_text(
        yaml.safe_dump({"exp_id": "H1", "kol": "H", "preprocess": "P2", "ozellik": "geo+tex", "threshold": 0.5})
    )
    import os
    old = os.environ.get("CDT_MODEL_DIR")
    os.environ["CDT_MODEL_DIR"] = str(d)
    with TestClient(create_app()) as client:
        yield client
    if old is None:
        os.environ.pop("CDT_MODEL_DIR", None)
    else:
        os.environ["CDT_MODEL_DIR"] = old


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health_and_model_info(api_client):
    r = api_client.get("/api/v1/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["device"] == "cpu" and d["model_loaded"] is True

    m = api_client.get("/api/v1/model-info")
    assert m.status_code == 200
    assert "tanı koymaz" in m.json()["disclaimer"]


def test_mobile_pwa_html(api_client):
    r = api_client.get("/mobile")
    assert r.status_code == 200 and "Saat Çizimi Analizi" in r.text


def test_analyze_multipart_valid_clock(api_client):
    page, _ = make_page(make_clock(400), seed=3)
    r = api_client.post(
        "/api/v1/analyze",
        files={"file": ("clock.jpg", _jpg_bytes(page), "image/jpeg")},
        data={"detector": "classic", "tta": "false", "return_images": "true"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert 0.0 <= d["prob"] <= 1.0
    assert d["band"] in ("dusuk", "belirsiz", "yuksek")
    assert d["detector_used"] == "classic"
    assert d["crop_base64"]
    assert d["disclaimer"] == DISCLAIMER


def test_analyze_json_base64_blank_page(api_client):
    blank = np.full((1600, 1200, 3), 245, np.uint8)
    b64 = base64.b64encode(_jpg_bytes(blank)).decode("ascii")
    r = api_client.post("/api/v1/analyze", json={"image_base64": b64, "detector": "classic"})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "analiz_edilemedi"
    assert d["prob"] is None
    assert "tanı koymaz" in d["disclaimer"]


def test_analyze_multipart_user_box(api_client):
    page, _ = make_page(make_clock(400), seed=5)
    r = api_client.post(
        "/api/v1/analyze",
        files={"file": ("clock.jpg", _jpg_bytes(page), "image/jpeg")},
        data={"detector": "classic", "tta": "false", "box": "0.5,0.5,0.4,0.4"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["detector_used"] == "user_box"
    assert d["status"] in ("ok", "analiz_edilemedi")


def test_pwa_manifest_sw_and_icon(api_client):
    r_m = api_client.get("/manifest.webmanifest")
    assert r_m.status_code == 200
    assert r_m.json()["display"] == "standalone"
    r_sw = api_client.get("/sw.js")
    assert r_sw.status_code == 200 and "cdt-pwa" in r_sw.text
    r_ic = api_client.get("/icon.svg")
    assert r_ic.status_code == 200 and "<svg" in r_ic.text


def test_oversized_inputs_are_rejected():
    import io

    import pytest
    from fastapi import HTTPException
    from PIL import Image

    from cdt import api

    buf = io.BytesIO()
    Image.new("1", (7000, 6000)).save(buf, "PNG")  # küçük dosya, 42 MP
    with pytest.raises(HTTPException) as err:
        api.decode_image_bytes(buf.getvalue())
    assert err.value.status_code == 413

    from fastapi.testclient import TestClient
    r = TestClient(api.create_app()).post("/api/v1/analyze", content=b"x" * (api.MAX_BODY_BYTES + 1),
                                          headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_pwa_png_icons_and_manifest(api_client):
    for size in (192, 512):
        r = api_client.get(f"/icon-{size}.png")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (size, size)
    sizes = {i["sizes"] for i in api_client.get("/manifest.webmanifest").json()["icons"]}
    assert {"192x192", "512x512"} <= sizes


def test_access_token_protects_analyze(api_client, monkeypatch):
    monkeypatch.setenv("CDT_ACCESS_TOKEN", "gizli-kod")
    page, _ = make_page(make_clock(400, seed=1), seed=2)
    raw = cv2.imencode(".jpg", page)[1].tobytes()
    files = {"file": ("a.jpg", raw, "image/jpeg")}
    assert api_client.post("/api/v1/analyze", files=files).status_code == 401
    assert api_client.post("/api/v1/analyze", files=files, headers={"X-Access-Token": "yanlis"}).status_code == 401
    ok = api_client.post("/api/v1/analyze", files=files, headers={"X-Access-Token": "gizli-kod"})
    assert ok.status_code == 200
    assert api_client.get("/api/v1/health").status_code == 200
