import numpy as np

from cdt.audit import global_stats

KEYS = {"bright_mean", "bright_std", "r_mean", "g_mean", "b_mean", "sat_mean", "sharpness"}


def test_global_stats_keys_and_range():
    img = np.full((50, 60, 3), 128, np.uint8)
    s = global_stats(img)
    assert set(s) == KEYS
    assert s["bright_std"] == 0 and s["sharpness"] == 0
    assert abs(s["bright_mean"] - 128) < 1e-6


def test_global_stats_detects_contrast():
    img = np.zeros((50, 60, 3), np.uint8)
    img[:, 30:] = 255
    s = global_stats(img)
    assert s["bright_std"] > 100 and s["sharpness"] > 0
