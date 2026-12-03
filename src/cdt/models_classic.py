"""Klasik sınıflandırıcı hatları (fold içi doldurma, ölçekleme, HOG-PCA, SMOTE/ADASYN/Jitter,
gruplu sızıntısız iç-CV, Youden eşik kalibrasyonu) ve K/H kolları."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from cdt.config import ROOT, Experiment, load_yaml
from cdt.evaluate import register_arm

BLIND = ["bright_mean", "bright_std", "r_mean", "g_mean", "b_mean", "sat_mean", "sharpness", "file_kb"]
SESSION = ["session_code", "time_minutes"]


class SafeFeatureJitterSampler:
    """Eğitim katında azınlık sınıfını konveks kombinasyon + hafif Gauss gürültüsü ile dengeler."""

    def __init__(self, noise_scale: float = 0.05, random_state: int = 42):
        self.noise_scale = noise_scale
        self.random_state = random_state

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        vals, counts = np.unique(y, return_counts=True)
        if len(vals) < 2 or counts.min() == counts.max():
            return X, y
        maj_cls = vals[np.argmax(counts)]
        min_cls = vals[np.argmin(counts)]
        n_need = int(counts.max() - counts.min())
        X_min = X[y == min_cls]
        if len(X_min) < 2:
            return X, y
        rng = np.random.default_rng(self.random_state)
        stds = np.maximum(X_min.std(axis=0), 1e-6)
        syn = []
        for _ in range(n_need):
            i, j = rng.integers(0, len(X_min), size=2)
            alpha = float(rng.uniform(0.15, 0.85))
            pt = alpha * X_min[i] + (1.0 - alpha) * X_min[j]
            pt = pt + rng.normal(0.0, self.noise_scale, size=X.shape[1]) * stds
            syn.append(pt)
        X_syn = np.vstack(syn)
        return np.vstack([X, X_syn]), np.concatenate([y, np.full(n_need, min_cls, dtype=y.dtype)])

    def get_params(self, deep=True):
        return {"noise_scale": self.noise_scale, "random_state": self.random_state}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


class SafeOversampler:
    """SMOTE veya ADASYN; küçük azınlıkta hata verirse SMOTE/jitter'a düşer."""

    def __init__(self, method: str = "adasyn", random_state: int = 42):
        self.method = method
        self.random_state = random_state

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        min_n = int(np.bincount(y).min())
        if min_n <= 1:
            return X, y
        k = min(3, min_n - 1)
        try:
            if self.method == "adasyn":
                return ADASYN(n_neighbors=k, random_state=self.random_state).fit_resample(X, y)
            return SMOTE(k_neighbors=k, random_state=self.random_state).fit_resample(X, y)
        except Exception:
            try:
                return SMOTE(k_neighbors=k, random_state=self.random_state).fit_resample(X, y)
            except Exception:
                return SafeFeatureJitterSampler(random_state=self.random_state).fit_resample(X, y)

    def get_params(self, deep=True):
        return {"method": self.method, "random_state": self.random_state}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """Öznitelik sayısı k'dan küçükse k'yı otomatik sınırlar."""

    def __init__(self, k: int = 30):
        self.k = k

    def fit(self, X, y=None):
        k_eff = min(self.k, X.shape[1]) if self.k != "all" else "all"
        self._sel = SelectKBest(f_classif, k=k_eff).fit(X, y)
        return self

    def transform(self, X):
        return self._sel.transform(X)


class SafePCA(BaseEstimator, TransformerMixin):
    """Fold içi düşük boyutlu PCA darboğazı; n_components < n_samples olacak şekilde güvence verir."""

    def __init__(self, n_components: int = 8, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        k = max(1, min(int(self.n_components), max(1, X.shape[0] - 1), X.shape[1]))
        self._pca = PCA(n_components=k, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self._pca.transform(np.asarray(X, dtype=float))


class CosinePrototypeClassifier(BaseEstimator, ClassifierMixin):
    """0 hiperparametreli L2-kosinüs sınıf prototipi sınıflandırıcı (yüksek boyutlu küçük örneklem için)."""

    def __init__(self, scale: float = 5.0):
        self.scale = scale

    @staticmethod
    def _l2_rows(X: np.ndarray) -> np.ndarray:
        norm = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X / norm

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        Xn = self._l2_rows(X)
        self.classes_ = np.array([0, 1])
        m1 = Xn[y == 1].mean(axis=0) if np.any(y == 1) else np.zeros(X.shape[1], dtype=float)
        m0 = Xn[y == 0].mean(axis=0) if np.any(y == 0) else np.zeros(X.shape[1], dtype=float)
        self.mu1_ = m1 / max(float(np.linalg.norm(m1)), 1e-12)
        self.mu0_ = m0 / max(float(np.linalg.norm(m0)), 1e-12)
        return self

    def predict_proba(self, X):
        Xn = self._l2_rows(np.asarray(X, dtype=float))
        s = Xn @ self.mu1_ - Xn @ self.mu0_
        p1 = 1.0 / (1.0 + np.exp(-np.clip(self.scale * s, -20.0, 20.0)))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _clf(model: str, seed: int):
    if model in ("lr", "lr_l2norm", "lr_kbest", "pca_lr"):
        return LogisticRegression(class_weight="balanced", max_iter=5000)
    if model == "nc_cosine":
        return CosinePrototypeClassifier(scale=5.0)
    if model == "lr_l1":
        return LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                  max_iter=5000, random_state=seed)
    if model == "lr_elastic":
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                                  class_weight="balanced", max_iter=5000, random_state=seed)
    if model in ("lda", "lda_kbest"):
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model == "svm_linear":
        return SVC(kernel="linear", class_weight="balanced", probability=True, random_state=seed)
    if model == "svm_rbf":
        return SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
    if model == "rf":
        n = load_yaml("configs/eval.yaml").get("rf_n_estimators", 300)
        return RandomForestClassifier(n, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
    if model == "rf_reg":
        n = load_yaml("configs/eval.yaml").get("rf_n_estimators", 300)
        return RandomForestClassifier(n, class_weight="balanced_subsample", max_depth=3, min_samples_leaf=4,
                                      max_features="sqrt", max_samples=0.7, random_state=seed, n_jobs=1)
    if model == "et":
        n = load_yaml("configs/eval.yaml").get("rf_n_estimators", 300)
        return ExtraTreesClassifier(n, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
    if model == "bag_lr":
        return BaggingClassifier(
            estimator=LogisticRegression(class_weight="balanced", max_iter=2000),
            n_estimators=25, max_samples=0.75, max_features=0.5, bootstrap=True,
            random_state=seed, n_jobs=1,
        )
    raise ValueError(model)


def make_pipeline(model: str, imbalance: str = "class_weight", hog_pca: int = 10, seed: int = 42):
    base_imb = imbalance.split("+")[0] if "+" in imbalance else imbalance
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    hogp = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("pca", PCA(hog_pca, random_state=seed))])
    prep = ColumnTransformer([("hog", hogp, make_column_selector(pattern=r"^hog_")),
                              ("rest", num, make_column_selector(pattern=r"^(?!hog_)"))])
    steps: list[tuple[str, object]] = [("prep", prep)]
    if model in ("lr_l2norm", "bag_lr"):
        steps.append(("norm", Normalizer(norm="l2")))
    if model in ("lr_kbest", "lda_kbest", "lda", "pca_lr"):
        steps.append(("var", VarianceThreshold(1e-7)))
    if model in ("lr_kbest", "lda_kbest"):
        steps.append(("select", SafeSelectKBest(k=30)))
    if model == "pca_lr":
        steps.append(("pca", SafePCA(n_components=8, random_state=seed)))
    if base_imb == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=seed)))
        return ImbPipeline(steps + [("clf", _clf(model, seed))])
    if base_imb == "adasyn":
        steps.append(("adasyn", SafeOversampler("adasyn", random_state=seed)))
        return ImbPipeline(steps + [("clf", _clf(model, seed))])
    if base_imb == "feat_jitter":
        steps.append(("jitter", SafeFeatureJitterSampler(random_state=seed)))
        return ImbPipeline(steps + [("clf", _clf(model, seed))])
    return Pipeline(steps + [("clf", _clf(model, seed))])


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Youden J = TPR - FPR maksimize eden karar eşiğini [0.15, 0.92] aralığında seçer;
    np.inf / ters skor uç durumlarında 0.5 döner."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    valid = np.isfinite(thr) & (tpr > 0.0) & (fpr < 1.0)
    if not np.any(valid):
        return 0.5
    j = tpr[valid] - fpr[valid]
    best_i = int(np.argmax(j))
    if j[best_i] <= 0.0:
        return 0.5
    return float(np.clip(thr[valid][best_i], 0.15, 0.92))


def f1macro_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """F1-Makro skorunu maksimize eden eşiği seçer; eşik aşırı öğrenmesini önlemek için 0.50'ye %25 büzüştürür."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    grid = np.linspace(0.20, 0.85, 66)
    best_t, best_s = 0.5, -1.0
    for t in grid:
        s = float(f1_score(y_true, (y_prob >= t).astype(int), average="macro", zero_division=0))
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_s, best_t = s, float(t)
    return float(np.clip(0.75 * best_t + 0.25 * 0.50, 0.20, 0.85))


def calibrate_to_half(probs: np.ndarray, thr: float) -> np.ndarray:
    """Monoton parçalı doğrusal dönüşüm: thr eşiği 0.5'e taşınır (ROC-AUC korunur)."""
    p = np.asarray(probs, dtype=float)
    if abs(thr - 0.5) < 1e-6:
        return p
    out = np.where(p < thr, 0.5 * (p / max(thr, 1e-6)),
                   0.5 + 0.5 * ((p - thr) / max(1.0 - thr, 1e-6)))
    return np.clip(out, 0.0, 1.0)


def _inner_splits_grouped(X_tr: pd.DataFrame, y_tr: np.ndarray, inner: int, seed: int):
    """Artırılmış kopyalar (#) varsa iç CV bölmelerini yalnızca orijinal görüntüler üzerinden kurar;
    aynı kök görüntünün kopyaları asla iç-eğitim ve iç-doğrulama arasında sızmaz."""
    idx_str = X_tr.index.astype(str)
    is_orig = ~idx_str.str.contains("#", regex=False)
    orig_pos = np.where(is_orig)[0]
    if len(orig_pos) < 4:
        orig_pos = np.arange(len(X_tr))
    y_orig = y_tr[orig_pos]
    k = min(inner, int(np.bincount(y_orig).min()))
    if k < 2:
        return [(np.arange(len(X_tr)), orig_pos)]
    base_ids = idx_str.str.split("#").str[0].to_numpy()
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    folds = []
    for tr_o, val_o in skf.split(np.zeros(len(orig_pos)), y_orig):
        val_pos = orig_pos[val_o]
        val_bases = set(base_ids[val_pos])
        tr_pos = np.array([i for i, b in enumerate(base_ids) if b not in val_bases], dtype=int)
        folds.append((tr_pos, val_pos))
    return folds


def fit_predict_nested(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, model: str, grid: dict,
                       inner: int = 4, seed: int = 42, imbalance: str = "class_weight",
                       return_threshold: bool = False):
    use_youden = "+youden" in imbalance or imbalance == "youden"
    use_f1macro = "+f1macro" in imbalance or imbalance == "f1macro"
    folds = _inner_splits_grouped(X_tr, y_tr, inner, seed)
    proto = make_pipeline(model, imbalance, seed=seed)
    cands = list(ParameterGrid(grid)) if grid else [{}]

    # Hız optimizasyonu: 'prep' (ColumnTransformer + PCA) tüm adaylardan bağımsızdır;
    # her iç fold'da bir kez fit/transform edilip tüm adaylar onun üzerinde değerlendirilir.
    prep_step = proto.named_steps["prep"]
    tail_steps = [(n, s) for n, s in proto.steps if n != "prep"]
    tail_cls = ImbPipeline if isinstance(proto, ImbPipeline) else Pipeline

    best_auc, best_params, best_oof_y, best_oof_p = -1.0, {}, None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepped_folds = []
        for tr_pos, val_pos in folds:
            pr = clone(prep_step).fit(X_tr.iloc[tr_pos], y_tr[tr_pos])
            prepped_folds.append((pr.transform(X_tr.iloc[tr_pos]), y_tr[tr_pos],
                                  pr.transform(X_tr.iloc[val_pos]), y_tr[val_pos]))

        for params in cands:
            oof_p, oof_y = [], []
            for Xf_tr, yf_tr, Xf_val, yf_val in prepped_folds:
                tail = tail_cls([(n, clone(s)) for n, s in tail_steps]).set_params(**params)
                tail.fit(Xf_tr, yf_tr)
                oof_p.extend(tail.predict_proba(Xf_val)[:, 1])
                oof_y.extend(yf_val)
            oof_p_arr, oof_y_arr = np.asarray(oof_p, dtype=float), np.asarray(oof_y)
            auc = float(roc_auc_score(oof_y_arr, oof_p_arr)) if len(np.unique(oof_y_arr)) == 2 else 0.5
            if auc > best_auc:
                best_auc, best_params, best_oof_y, best_oof_p = auc, params, oof_y_arr, oof_p_arr

        final_pipe = clone(proto).set_params(**best_params).fit(X_tr, y_tr)
        p = final_pipe.predict_proba(X_te)[:, 1]
    thr = 0.5
    if use_f1macro and best_oof_y is not None:
        thr = f1macro_threshold(best_oof_y, best_oof_p)
        p = calibrate_to_half(p, thr)
    elif use_youden and best_oof_y is not None:
        thr = youden_threshold(best_oof_y, best_oof_p)
        p = calibrate_to_half(p, thr)
    if return_threshold:
        return p, best_params, thr
    return p, best_params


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
    imb = exp.dengesizlik if exp.dengesizlik and exp.dengesizlik != "yok" else "class_weight"
    p, _ = fit_predict_nested(X_tr, y, X.loc[ok_te], exp.model, _grid(exp.model), seed=seed, imbalance=imb)
    out = pd.DataFrame({"image_id": test_ids, "y_prob": 0.5, "status": "analiz_edilemedi"}).set_index("image_id")
    out.loc[ok_te, "y_prob"], out.loc[ok_te, "status"] = p, "ok"
    return out.reset_index()
