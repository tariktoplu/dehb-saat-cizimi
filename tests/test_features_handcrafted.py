import math

import numpy as np

from cdt.config import load_yaml
from cdt.features_handcrafted import GEO_KEYS, geo_features, tex_features
from cdt.preprocess import preprocess
from tests.synthetic import make_clock

CFG = load_yaml("configs/preprocess.yaml")


def _bin(img):
    return preprocess(img, "P2", 256, CFG).image


def _gray(img):
    return preprocess(img, "P1", 256, CFG).image


def test_perfect_clock_geometry():
    f = geo_features(_bin(make_clock(512)))
    assert f["outer_circularity"] > 0.85
    assert 12 <= f["n_components"] <= 14
    assert f["quad_imbalance"] < 0.15
    assert f["max_angular_gap"] < 45


def test_missing_digits_increase_angular_gap():
    img = make_clock(512, digit_angles=[0, 30, 60, 90, 120, 150])
    assert geo_features(_bin(img))["max_angular_gap"] > 150


def test_no_hands_gives_nan_not_error():
    f = geo_features(_bin(make_clock(512, hands=False)))
    assert math.isnan(f["hand_angle_diff"])


def test_hands_angle_detected():
    f = geo_features(_bin(make_clock(512)))  # akrep 300°, yelkovan 60° → fark 120°
    assert abs(f["hand_angle_diff"] - 120) < 15


def test_features_finite_or_nan():
    for img in (make_clock(512), make_clock(512, hands=False), make_clock(512, n_digits=3)):
        f = {**geo_features(_bin(img)), **tex_features(_gray(img))}
        assert all(isinstance(v, float) and (math.isfinite(v) or math.isnan(v)) for v in f.values())


def test_feature_keys_stable():
    a = {**geo_features(_bin(make_clock(512))), **tex_features(_gray(make_clock(512)))}
    b = {**geo_features(_bin(make_clock(512, n_digits=4, hands=False))),
         **tex_features(_gray(make_clock(512, n_digits=4)))}
    assert list(a) == list(b)
    assert set(GEO_KEYS) <= set(a)


def test_empty_binary_gives_nans():
    f = geo_features(np.full((256, 256), 255, np.uint8))
    assert math.isnan(f["outer_circularity"]) and f["ink_ratio"] == 0


def test_open_circle_still_detects_interior_components():
    img = make_clock(512)
    # Sağ tarafta büyük bir çember boşluğu aç (açık kontur simülasyonu)
    img[220:300, 400:480] = 255
    f = geo_features(_bin(img))
    assert f["n_components"] >= 8
    assert f["contour_closure"] < 0.8
    assert not math.isnan(f["digit_angle_cv"])
    assert not math.isnan(f["ul_quad_ratio"])
    assert 0 <= f["ring_center_ratio"] <= 1 and 0 <= f["ring_mid_ratio"] <= 1 and 0 <= f["ring_outer_ratio"] <= 1
