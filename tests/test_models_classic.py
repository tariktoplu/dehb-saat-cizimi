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


@pytest.mark.parametrize("model", ["lr", "lr_l1", "lr_elastic", "lr_l2norm", "lr_kbest", "pca_lr", "nc_cosine", "bag_lr", "lda", "svm_linear", "svm_rbf", "rf", "rf_reg", "et"])
def test_all_models_give_probabilities(model):
    X, y = _data()
    p = make_pipeline(model).fit(X.iloc[:40], y[:40]).predict_proba(X.iloc[40:])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("imb", ["smote", "adasyn", "feat_jitter"])
def test_smote_pipeline_runs(imb):
    X, y = _data()
    p = make_pipeline("lr", imbalance=imb).fit(X.iloc[:40], y[:40]).predict_proba(X.iloc[40:])[:, 1]
    assert len(p) == 9


def test_grouped_inner_cv_never_leaks_augmented_copies():
    from cdt.models_classic import _inner_splits_grouped
    X, y = _data()
    X_orig = X.iloc[:40].copy()
    X_orig.index = [f"img_{i}" for i in range(40)]
    aug = X_orig.iloc[:10].copy()
    aug.index = [f"img_{i}#0" for i in range(10)]
    X_tr = pd.concat([X_orig, aug])
    y_tr = np.concatenate([y[:40], y[:10]])
    folds = _inner_splits_grouped(X_tr, y_tr, inner=4, seed=42)
    for tr_pos, val_pos in folds:
        tr_bases = {str(X_tr.index[i]).split("#")[0] for i in tr_pos}
        val_ids = [str(X_tr.index[i]) for i in val_pos]
        assert all("#" not in vid for vid in val_ids)
        assert tr_bases.isdisjoint(set(val_ids))


def test_youden_threshold_preserves_order_and_returns_valid_threshold():
    X, y = _data()
    p, best, thr = fit_predict_nested(X.iloc[:40], y[:40], X.iloc[40:], "lr", {"clf__C": [0.1, 1.0]},
                                      inner=4, seed=7, imbalance="class_weight+youden", return_threshold=True)
    assert 0.15 <= thr <= 0.92 and ((p >= 0) & (p <= 1)).all()


def test_youden_threshold_handles_inf_and_inverted_scores():
    from cdt.models_classic import youden_threshold
    # Ters sıralı olasılıklarda roc_curve thr[0]=inf (J=0) döndürür; 0.85'e yapışmamalı, 0.5 dönmeli
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert youden_threshold(y_true, y_prob) == 0.5


def test_strict_no_test_leakage_in_nested_cv():
    X, y = _data()
    X_tr, y_tr, X_te = X.iloc[:40], y[:40], X.iloc[40:].copy()
    p_clean, best_clean, thr_clean = fit_predict_nested(
        X_tr, y_tr, X_te, "lr", {"clf__C": [0.01, 0.1, 1.0]},
        inner=4, seed=42, imbalance="class_weight+youden", return_threshold=True
    )
    # Test setine aşırı uç değer ekle; diğer test örneklerinin olasılığı, seçilen C ve Youden eşiği değişmemeli
    X_te_corrupt = X_te.copy()
    X_te_corrupt.iloc[0, :] = 1e6
    p_corrupt, best_corrupt, thr_corrupt = fit_predict_nested(
        X_tr, y_tr, X_te_corrupt, "lr", {"clf__C": [0.01, 0.1, 1.0]},
        inner=4, seed=42, imbalance="class_weight+youden", return_threshold=True
    )
    assert best_clean == best_corrupt and thr_clean == thr_corrupt
    assert np.allclose(p_clean[1:], p_corrupt[1:])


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


def test_safe_pca_fits_train_only_without_test_leakage():
    X, y = _data()
    tr, te = X.iloc[:40], X.iloc[40:].copy()
    pipe = make_pipeline("pca_lr").fit(tr, y[:40])
    comps_before = pipe.named_steps["pca"]._pca.components_.copy()
    te_corrupt = te.copy()
    te_corrupt.iloc[0, :] = 1e6
    p1 = pipe.predict_proba(te)[:, 1]
    p2 = pipe.predict_proba(te_corrupt)[:, 1]
    assert np.allclose(pipe.named_steps["pca"]._pca.components_, comps_before)
    assert np.allclose(p1[1:], p2[1:])


def test_cosine_prototype_classifier_separates_synthetic_data():
    from sklearn.metrics import roc_auc_score
    X, y = _data()
    p = make_pipeline("nc_cosine").fit(X.iloc[:40], y[:40]).predict_proba(X.iloc[40:])[:, 1]
    assert roc_auc_score(y[40:], p) > 0.85


def test_f1macro_threshold_bounds_and_shrinkage():
    from cdt.models_classic import f1macro_threshold
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    thr = f1macro_threshold(y_true, y_prob)
    assert 0.20 <= thr <= 0.85
    assert f1macro_threshold(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.8])) == 0.5


def test_f1macro_nested_cv_no_test_leakage():
    X, y = _data()
    X_tr, y_tr, X_te = X.iloc[:40], y[:40], X.iloc[40:].copy()
    p1, b1, t1 = fit_predict_nested(X_tr, y_tr, X_te, "bag_lr", {"clf__estimator__C": [0.1, 0.5]},
                                    inner=4, seed=42, imbalance="class_weight+f1macro", return_threshold=True)
    X_te_corrupt = X_te.copy()
    X_te_corrupt.iloc[0, :] = 1e6
    p2, b2, t2 = fit_predict_nested(X_tr, y_tr, X_te_corrupt, "bag_lr", {"clf__estimator__C": [0.1, 0.5]},
                                    inner=4, seed=42, imbalance="class_weight+f1macro", return_threshold=True)
    assert b1 == b2 and t1 == t2 and 0.20 <= t1 <= 0.85
    assert np.allclose(p1[1:], p2[1:])
