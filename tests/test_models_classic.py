import numpy as np
import pandas as pd
import pytest

from cdt.config import Experiment
from cdt.models_classic import arm_k, fit_predict_nested, make_pipeline


def _data(n=49, seed=0, n_hog=30):
    rng = np.random.default_rng(seed)
    y = np.array([1] * 39 + [0] * 10)[:n]
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    X["f0"] += y * 2.0
    for i in range(n_hog):
        X[f"hog_{i}"] = rng.normal(size=n)
    X.loc[3, "f1"] = np.nan
    order = list(range(32)) + list(range(39, 47)) + list(range(32, 39)) + [47, 48]  # ilk 40'ta 8 sağlam
    return X.iloc[order].reset_index(drop=True), y[order]


def test_pipeline_fits_scaler_on_train_only():
    X, y = _data()
    tr, te = X.iloc[:40], X.iloc[40:].copy()
    pipe = make_pipeline("lr").fit(tr, y[:40])
    ct = pipe.named_steps["prep"]
    mean_before = ct.named_transformers_["rest"].named_steps["scale"].mean_.copy()
    te.iloc[0, 0] = 1e6
    pipe.predict_proba(te)
    assert np.allclose(ct.named_transformers_["rest"].named_steps["scale"].mean_, mean_before)
    assert np.allclose(mean_before[0], tr["f0"].mean())


@pytest.mark.parametrize("model", ["lr", "svm_linear", "svm_rbf", "rf"])
def test_all_models_give_probabilities(model):
    X, y = _data()
    p = make_pipeline(model).fit(X.iloc[:40], y[:40]).predict_proba(X.iloc[40:])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_smote_pipeline_runs():
    X, y = _data()
    p = make_pipeline("lr", imbalance="smote").fit(X.iloc[:40], y[:40]).predict_proba(X.iloc[40:])[:, 1]
    assert len(p) == 9


def test_nested_cv_selects_from_grid_and_is_seeded():
    X, y = _data()
    grid = {"clf__C": [0.01, 1.0]}
    p1, best1 = fit_predict_nested(X.iloc[:40], y[:40], X.iloc[40:], "lr", grid, inner=4, seed=7)
    p2, best2 = fit_predict_nested(X.iloc[:40], y[:40], X.iloc[40:], "lr", grid, inner=4, seed=7)
    assert best1["clf__C"] in (0.01, 1.0) and best1 == best2 and np.allclose(p1, p2)


def test_k0_predicts_train_prevalence():
    exp = Experiment(id="K0", kol="K", rol="kontrol", roi="yok", preprocess="yok", augment="A0",
                     ozellik="yok", model="majority", dengesizlik="yok", tekrar=10, kaynak=["52"])
    train = pd.DataFrame({"image_id": [f"a{i}" for i in range(40)], "label": [1] * 32 + [0] * 8})
    out = arm_k(exp, train, ["x1", "x2"], seed=0)
    assert list(out.columns) == ["image_id", "y_prob", "status"]
    assert np.allclose(out.y_prob, 0.8) and (out.status == "ok").all()
