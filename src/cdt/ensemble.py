"""Kontroller (K2 maskeli sayfa, K3 permütasyon), topluluklar (E1, E2) ve kollar arası karşılaştırma."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cdt.config import ROOT, get_experiment
from cdt.metrics import compute_metrics, paired_bootstrap_delta


def mask_clock(img_bgr: np.ndarray, box, pad: float = 0.05) -> np.ndarray:
    """Saat kutusunu (biraz paylı) sayfanın yerel medyan rengiyle doldurur."""
    H, W = img_bgr.shape[:2]
    xc, yc, w, h = box
    x0, y0 = max(0, int((xc - w / 2 - pad * w) * W)), max(0, int((yc - h / 2 - pad * h) * H))
    x1, y1 = min(W, int((xc + w / 2 + pad * w) * W)), min(H, int((yc + h / 2 + pad * h) * H))
    out = img_bgr.copy()
    ring = np.concatenate([img_bgr[max(0, y0 - 20):y0, x0:x1].reshape(-1, 3),
                           img_bgr[y1:y1 + 20, x0:x1].reshape(-1, 3)])
    fill = np.median(ring, axis=0) if len(ring) else np.median(img_bgr.reshape(-1, 3), axis=0)
    out[y0:y1, x0:x1] = fill.astype(np.uint8)
    return out


def _pred(d: Path) -> pd.DataFrame:
    return pd.read_csv(Path(d) / "predictions.csv")


def ensemble_predictions(run_dirs: list[Path]) -> pd.DataFrame:
    preds = [_pred(d) for d in run_dirs]
    common = set.intersection(*[set(p["repeat"]) for p in preds])
    base = preds[0][preds[0]["repeat"].isin(common)][["image_id", "repeat", "fold", "y_true"]].copy()
    probs = [p[p["repeat"].isin(common)].set_index(["repeat", "image_id"])["y_prob"] for p in preds]
    base["y_prob"] = np.mean([pr.loc[list(zip(base["repeat"], base["image_id"]))].to_numpy() for pr in probs], axis=0)
    base["status"] = "ok"
    return base.reset_index(drop=True)


def _mean_probs(d: Path, repeats: set | None = None) -> pd.DataFrame:
    p = _pred(d)
    if repeats is not None:
        p = p[p["repeat"].isin(repeats)]
    return p.groupby("image_id").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))


def comparison_table(reference: Path, others: list[Path], n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for o in others:
        common = set(_pred(reference)["repeat"]) & set(_pred(o)["repeat"])
        a, b = _mean_probs(reference, common), _mean_probs(o, common)
        b = b.loc[a.index]
        d, lo, hi = paired_bootstrap_delta(a.y_true, a.y_prob, b.y_prob, "auc", n_boot)
        dm = compute_metrics(a.y_true, a.y_prob)["mcc"] - compute_metrics(a.y_true, b.y_prob)["mcc"]
        rows.append({"reference": Path(reference).name, "other": Path(o).name, "delta_auc": d,
                     "delta_auc_lo": lo, "delta_auc_hi": hi, "delta_mcc": dm,
                     "excludes_zero": bool(lo > 0 or hi < 0), "common_repeats": len(common)})
    return pd.DataFrame(rows)


def latest_run(name: str) -> Path:
    runs = sorted(d for d in (ROOT / "runs").glob(f"*_{name}_splits_v1") if (d / "predictions.csv").exists())
    if not runs:
        raise FileNotFoundError(name)
    return runs[-1]


def run_ensemble(exp_id: str) -> Path:
    from cdt.evaluate import finalize_run
    exp = get_experiment(exp_id)
    members = [latest_run(m) for m in exp.ozellik.split("|")]
    pred = ensemble_predictions(members)
    pred.insert(0, "exp_id", exp_id)
    out = ROOT / "runs" / f"{dt.date.today():%Y%m%d}_{exp_id}_splits_v1"
    return finalize_run(pred, exp, sorted(pred["repeat"].unique().tolist()), {"members": [m.name for m in members]}, out)


def run_permutation(exp_id: str, n_perm: int = 1000, repeat: int = 0, seed: int = 42) -> dict:
    """K3: etiket permütasyon testi. Hesap bütçesi için tek tekrar (5 fold) ve sabit C=1 (iç ızgara yok);
    gözlenen AUC aynı basitleştirilmiş protokolle hesaplanır."""
    from cdt.evaluate import _load_inputs
    from cdt.features_deep import embedding_table
    from cdt.features_handcrafted import feature_table
    from cdt.metrics import permutation_pvalue
    from cdt.models_classic import make_pipeline
    from cdt.splits import iter_folds
    from sklearn.metrics import roc_auc_score
    exp = get_experiment(exp_id)
    manifest, splits = _load_inputs()
    ids = list(manifest.image_id)
    if exp.kol == "H":
        X = feature_table(ids, tuple(exp.ozellik.split("+")), roi=exp.roi)
    else:
        X = embedding_table(ids, exp.ozellik.split("+")[0], exp.preprocess, 224, exp.roi)
    folds = list(iter_folds(splits, manifest, [repeat]))
    pos = {i: k for k, i in enumerate(ids)}

    def score(y: np.ndarray) -> float:
        p = np.zeros(len(ids))
        for _, _, tr, te in folds:
            ti, si = [pos[i] for i in tr], [pos[i] for i in te]
            pipe = make_pipeline(exp.model, seed=seed).set_params(clf__C=1.0) if exp.model != "rf" \
                else make_pipeline(exp.model, seed=seed)
            pipe.fit(X.iloc[ti], y[ti])
            p[si] = pipe.predict_proba(X.iloc[si])[:, 1]
        return float(roc_auc_score(y, p))
    y = manifest.label.to_numpy()
    obs = score(y)
    pval = permutation_pvalue(score, y, n_perm=n_perm, seed=seed)
    res = {"exp_id": exp_id, "roi": exp.roi, "observed_auc_simplified": obs, "p_value": pval, "n_perm": n_perm,
           "repeat": repeat}
    out = ROOT / "runs" / f"{dt.date.today():%Y%m%d}_K3_{exp_id}_{exp.roi}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "permutation.json").write_text(json.dumps(res, indent=2))
    return res
