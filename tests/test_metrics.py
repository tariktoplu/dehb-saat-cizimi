import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score

from cdt.metrics import (bootstrap_ci, compute_metrics, expected_calibration_error,
                         paired_bootstrap_delta, permutation_pvalue, wilson_ci)


def test_majority_baseline_values():
    y = np.array([1] * 39 + [0] * 10)
    m = compute_metrics(y, np.ones(49))
    assert m["accuracy"] == pytest.approx(39 / 49)
    assert m["bal_acc"] == pytest.approx(0.5)
    assert m["mcc"] == pytest.approx(0.0)
    assert m["f1_dehb"] == pytest.approx(0.886, abs=1e-3)
    assert m["specificity"] == 0 and m["sensitivity"] == 1


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    m = compute_metrics(y, p)
    pred = (p >= 0.5).astype(int)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["bal_acc"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert m["tp"] + m["fn"] == y.sum()


def test_wilson_9_of_10():
    lo, hi = wilson_ci(9, 10)
    assert lo == pytest.approx(0.596, abs=0.002) and hi == pytest.approx(0.982, abs=0.002)


def test_bootstrap_ci_contains_point_estimate_and_is_seeded():
    rng = np.random.default_rng(1)
    y = np.array([1] * 39 + [0] * 10)
    p = np.clip(y * 0.4 + rng.random(49) * 0.6, 0, 1)
    lo, hi = bootstrap_ci(y, p, "auc", n_boot=500, seed=3)
    assert lo <= roc_auc_score(y, p) <= hi
    assert (lo, hi) == bootstrap_ci(y, p, "auc", n_boot=500, seed=3)


def test_paired_delta_zero_for_identical_predictions():
    rng = np.random.default_rng(2)
    y = np.array([1] * 39 + [0] * 10)
    p = rng.random(49)
    d, lo, hi = paired_bootstrap_delta(y, p, p, n_boot=300)
    assert d == 0 and lo <= 0 <= hi


def test_permutation_pvalue_small_for_separable_large_for_random():
    y = np.array([1] * 39 + [0] * 10)
    good = y * 0.8 + 0.1
    rnd = np.random.default_rng(4).random(49)
    assert permutation_pvalue(lambda yy: roc_auc_score(yy, good), y, n_perm=300) < 0.01
    assert permutation_pvalue(lambda yy: roc_auc_score(yy, rnd), y, n_perm=300) > 0.05


def test_expected_calibration_error():
    y = np.array([0, 0, 1, 1] * 25)
    well = np.array([0.02, 0.03, 0.97, 0.98] * 25)
    overconf_wrong = np.array([0.99, 0.99, 0.01, 0.01] * 25)
    assert expected_calibration_error(y, well, n_bins=5) <= 0.05
    assert expected_calibration_error(y, overconf_wrong, n_bins=5) > 0.5
