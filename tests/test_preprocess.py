import cv2
import numpy as np
import pytest

from cdt.config import load_yaml
from cdt.preprocess import preprocess
from tests.synthetic import make_clock

CFG = load_yaml("configs/preprocess.yaml")


def _gradient(img, lo=0.5, hi=1.0):
    g = np.linspace(lo, hi, img.shape[1])[None, :, None]
    return np.clip(img.astype(np.float64) * g, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("variant,shape", [("P0", (224, 224)), ("P1", (224, 224)),
                                           ("P2", (224, 224)), ("P3", (224, 224, 3)),
                                           ("P4", (224, 224, 3))])
def test_shapes_and_dtypes(variant, shape):
    r = preprocess(make_clock(400), variant, 224, CFG)
    assert r.valid and r.image.shape == shape and r.image.dtype == np.uint8


def test_p2_is_binary():
    r = preprocess(make_clock(400), "P2", 224, CFG)
    assert set(np.unique(r.image)) <= {0, 255}


def test_p1_removes_illumination_gradient():
    img = _gradient(make_clock(400))
    p0 = preprocess(img, "P0", 224, CFG).image.astype(float)
    p1 = preprocess(img, "P1", 224, CFG).image.astype(float)

    def bg_diff(a):
        mask = a >= np.percentile(a, 40)  # zemin pikselleri
        left, right = a[:, :112][mask[:, :112]], a[:, 112:][mask[:, 112:]]
        return abs(left.mean() - right.mean())
    assert bg_diff(p0) > 40
    assert bg_diff(p1) < 10


def test_p2_invariant_to_global_brightness():
    img = make_clock(400)
    dark = (img.astype(float) * 0.7).astype(np.uint8)
    a = preprocess(img, "P2", 224, CFG).image
    b = preprocess(dark, "P2", 224, CFG).image
    assert (a == b).mean() >= 0.98


def test_blank_is_invalid():
    r = preprocess(np.full((400, 400, 3), 250, np.uint8), "P1", 224, CFG)
    assert not r.valid and r.reason == "bos"


def test_black_is_invalid():
    r = preprocess(np.zeros((400, 400, 3), np.uint8), "P1", 224, CFG)
    assert not r.valid and r.reason == "cok_koyu"


def test_tiny_crop_is_invalid():
    r = preprocess(cv2.resize(make_clock(400), (40, 40)), "P1", 224, CFG)
    assert not r.valid and r.reason == "cok_kucuk"


def test_severe_blur_is_invalid():
    blur = cv2.GaussianBlur(make_clock(400), (0, 0), 9.0)
    r = preprocess(blur, "P4", 224, CFG)
    assert not r.valid and r.reason == "cok_bulanik"


def test_p4_resists_jpeg_artifacts():
    img = make_clock(400)
    # Kağıt zeminine hafif doku + sert JPEG sıkıştırma ekle
    rng = np.random.default_rng(7)
    noisy = np.clip(img.astype(np.int16) + rng.integers(-12, 13, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
    assert ok
    comp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    p1_diff = np.abs(preprocess(img, "P1", 224, CFG).image.astype(float)
                     - preprocess(comp, "P1", 224, CFG).image.astype(float)).mean()
    p4_diff = np.abs(preprocess(img, "P4", 224, CFG).image.astype(float)
                     - preprocess(comp, "P4", 224, CFG).image.astype(float)).mean()
    assert p4_diff < p1_diff / 2.5
