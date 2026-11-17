"""Klasik sınıflandırıcı hatları (fold içi doldurma, ölçekleme, HOG-PCA, SMOTE) ve K/H kolları."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cdt.config import ROOT, Experiment, load_yaml
from cdt.evaluate import register_arm

BLIND = ["bright_mean", "bright_std", "r_mean", "g_mean", "b_mean", "sat_mean", "sharpness", "file_kb"]
SESSION = ["session_code", "time_minutes"]


def _clf(model: str, seed: int):
    if model == "lr":
        return LogisticRegression(class_weight="balanced", max_iter=5000)
    if model == "svm_linear":
        return SVC(kernel="linear", class_weight="balanced", probability=True, random_state=seed)
    if model == "svm_rbf":
        return SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
    if model == "rf":
        n = load_yaml("configs/eval.yaml").get("rf_n_estimators", 300)
        return RandomForestClassifier(n, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    raise ValueError(model)


def make_pipeline(model: str, imbalance: str = "class_weight", hog_pca: int = 10, seed: int = 42):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    hogp = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("pca", PCA(hog_pca, random_state=seed))])
    prep = ColumnTransformer([("hog", hogp, make_column_selector(pattern=r"^hog_")),
                              ("rest", num, make_column_selector(pattern=r"^(?!hog_)"))])
    steps = [("prep", prep)]
    if imbalance == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=seed)))
        return ImbPipeline(steps + [("clf", _clf(model, seed))])
    return Pipeline(steps + [("clf", _clf(model, seed))])


def fit_predict_nested(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, model: str, grid: dict,
                       inner: int = 4, seed: int = 42, imbalance: str = "class_weight") -> tuple[np.ndarray, dict]:
    k = min(inner, int(np.bincount(y_tr).min()))
    gs = GridSearchCV(make_pipeline(model, imbalance, seed=seed), grid, scoring="roc_auc",
                      cv=StratifiedKFold(k, shuffle=True, random_state=seed), n_jobs=1, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(X_tr, y_tr)
    return gs.predict_proba(X_te)[:, 1], gs.best_params_


def _grid(model: str) -> dict:
    return load_yaml("configs/eval.yaml")["grids"][model]


def _ok(test_ids, p) -> pd.DataFrame:
    return pd.DataFrame({"image_id": list(test_ids), "y_prob": np.asarray(p, float), "status": "ok"})


def blind_table() -> pd.DataFrame:
    runs = sorted((ROOT / "runs").glob("*_audit/blind_features.csv"))
    if not runs:
        raise FileNotFoundError("Önce 'cdt audit' çalıştırın")
    return pd.read_csv(runs[-1]).set_index("image_id")


@register_arm("K")
def arm_k(exp: Experiment, train: pd.DataFrame, test_ids: list[str], seed: int) -> pd.DataFrame:
    y = train["label"].to_numpy()
    if exp.model == "majority":
        return _ok(test_ids, np.full(len(test_ids), y.mean()))
    if exp.ozellik in ("blind", "blind_session"):
        cols = BLIND + (SESSION if exp.ozellik == "blind_session" else [])
        t = blind_table()[cols]
        p, _ = fit_predict_nested(t.loc[train.image_id], y, t.loc[test_ids], exp.model, _grid(exp.model),
                                  seed=seed)
        return _ok(test_ids, p)
    if exp.ozellik == "resnet50_masked_page":
        from cdt.features_deep import masked_page_table
        ids = list(train.image_id) + list(test_ids)
        X = masked_page_table(ids, "resnet50", exp.preprocess, 224, exp.roi)
        p, _ = fit_predict_nested(X.loc[train.image_id], y, X.loc[test_ids], exp.model, _grid(exp.model), seed=seed)
        return _ok(test_ids, p)
    raise NotImplementedError(f"K kolu {exp.id}: {exp.ozellik} (K3 için 'cdt perm' kullanın)")


def _augmented_rows(train: pd.DataFrame, exp: Experiment, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    from cdt.augment import augmented_feature_rows
    return augmented_feature_rows(train, exp.augment, exp.roi, seed)


@register_arm("H")
def arm_h(exp: Experiment, train: pd.DataFrame, test_ids: list[str], seed: int) -> pd.DataFrame:
    from cdt.features_handcrafted import feature_table
    groups = tuple(exp.ozellik.split("+"))
    X = feature_table(list(train.image_id) + list(test_ids), groups, roi=exp.roi)
    invalid = X.isna().all(axis=1)
    tr_ids = [i for i in train.image_id if not invalid[i]]
    y = train.set_index("image_id").loc[tr_ids, "label"].to_numpy()
    X_tr = X.loc[tr_ids]
    if exp.augment != "A0":
        Xa, ya = _augmented_rows(train[train.image_id.isin(tr_ids)], exp, seed)
        X_tr, y = pd.concat([X_tr, Xa[X_tr.columns]]), np.concatenate([y, ya])
    ok_te = [i for i in test_ids if not invalid[i]]
    imb = "smote" if exp.dengesizlik == "smote" else "class_weight"
    p, _ = fit_predict_nested(X_tr, y, X.loc[ok_te], exp.model, _grid(exp.model), seed=seed, imbalance=imb)
    out = pd.DataFrame({"image_id": test_ids, "y_prob": 0.5, "status": "analiz_edilemedi"}).set_index("image_id")
    out.loc[ok_te, "y_prob"], out.loc[ok_te, "status"] = p, "ok"
    return out.reset_index()
