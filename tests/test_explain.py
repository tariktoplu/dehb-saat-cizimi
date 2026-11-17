import numpy as np
import pandas as pd
import pytest
import torch

from cdt.explain import energy_inside_box, feature_importance_from, gradcam
from tests.synthetic import make_clock


def _model():
    import torchvision.models as tvm
    torch.manual_seed(0)
    m = tvm.resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    return m.eval(), m.layer4


def test_gradcam_shape_range_deterministic():
    m, layer = _model()
    img = make_clock(160)
    a = gradcam(m, img, layer)
    b = gradcam(m, img, layer)
    assert a.shape == (160, 160) and a.min() >= 0 and a.max() <= 1
    assert np.allclose(a, b)


def test_energy_inside_box_bounds():
    h = np.zeros((100, 100))
    h[40:60, 40:60] = 1
    assert energy_inside_box(h, (0.5, 0.5, 0.4, 0.4)) == pytest.approx(1.0)
    assert energy_inside_box(h, (0.1, 0.1, 0.1, 0.1)) == pytest.approx(0.0)
    assert np.isnan(energy_inside_box(np.zeros((10, 10)), (0.5, 0.5, 0.2, 0.2)))


def test_importance_table_has_all_features():
    rng = np.random.default_rng(0)
    y = np.array([1] * 30 + [0] * 10)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=["geo_a", "geo_b", "tex_c", "tex_d"])
    X["geo_a"] += 2 * y
    folds = [(list(range(0, 32)), list(range(32, 40))), (list(range(8, 40)), list(range(0, 8)))]
    t = feature_importance_from(X, y, folds, model="lr")
    assert set(t["feature"]) == set(X.columns)
    assert t.sort_values("coef_abs_mean", ascending=False).iloc[0]["feature"] == "geo_a"
