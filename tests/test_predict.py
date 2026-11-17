import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from cdt import predict
from cdt.config import load_yaml
from cdt.features_handcrafted import compute_image_features
from cdt.models_classic import make_pipeline
from cdt.predict import DISCLAIMER, analyze, band_for
from tests.synthetic import make_clock, make_page


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    pcfg = load_yaml("configs/preprocess.yaml")
    rows = [compute_image_features(make_clock(400, seed=s, hands=bool(s % 2)), 256, pcfg) for s in range(12)]
    X = pd.DataFrame(rows)
    y = np.array([s % 2 for s in range(12)])
    pipe = make_pipeline("lr").fit(X, y)
    joblib.dump({"pipeline": pipe, "columns": list(X.columns)}, d / "pipeline.joblib")
    (d / "meta.yaml").write_text(yaml.safe_dump({"exp_id": "H1", "kol": "H", "preprocess": "P2", "ozellik": "geo+tex"}))
    return d


def _write(tmp_path, img, name):
    p = tmp_path / name
    cv2.imwrite(str(p), img)
    return p


def test_blank_page_returns_analiz_edilemedi(tmp_path, model_dir):
    r = analyze(_write(tmp_path, np.full((1600, 1200, 3), 245, np.uint8), "b.jpg"), model_dir)
    assert r.status == "analiz_edilemedi" and r.reason in ("saat_bulunamadi", "bos") and r.prob is None


def test_black_image_returns_analiz_edilemedi(tmp_path, model_dir):
    r = analyze(_write(tmp_path, np.zeros((1600, 1200, 3), np.uint8), "k.jpg"), model_dir)
    assert r.status == "analiz_edilemedi"


def test_valid_synthetic_page_returns_prob_in_unit_interval(tmp_path, model_dir):
    page, _ = make_page(make_clock(400), seed=3)
    r = analyze(_write(tmp_path, page, "v.jpg"), model_dir)
    assert r.status == "ok" and 0 <= r.prob <= 1 and r.band in ("dusuk", "belirsiz", "yuksek")
    assert r.crop is not None and "geo_n_components" in r.features


def test_band_thresholds():
    assert band_for(0.45) == "belirsiz" and band_for(0.2) == "dusuk" and band_for(0.8) == "yuksek"


def test_disclaimer_always_present_and_non_diagnostic(tmp_path, model_dir):
    r = analyze(_write(tmp_path, np.full((800, 600, 3), 245, np.uint8), "d.jpg"), model_dir)
    assert "tanı koymaz" in r.disclaimer and r.disclaimer == DISCLAIMER


def test_detector_fallback_to_classic(tmp_path, model_dir, monkeypatch):
    (model_dir / "y0.pt").write_bytes(b"x")
    called = {}
    monkeypatch.setattr(predict, "_detect_yolo", lambda img, w: None)
    orig = predict.detect_clock_classic

    def spy(img, cfg):
        called["classic"] = True
        return orig(img, cfg)
    monkeypatch.setattr(predict, "detect_clock_classic", spy)
    page, _ = make_page(make_clock(400), seed=4)
    analyze(_write(tmp_path, page, "f.jpg"), model_dir)
    (model_dir / "y0.pt").unlink()
    assert called.get("classic")
