"""Tüm ana/yeni kolların F1 (DEHB & Makro), karışıklık matrisi ve yeni anti-overfit F1 kollarının doğrulama betiği.

Çıktı: docs/raporlar/f1_ve_karisiklik_matrisi.md
Ham görüntüleri görsel olarak açmaz; yalnızca önbellekteki/sayısal çıktılarla çalışır.
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import multiprocessing as mp
import time
import warnings

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from cdt.augment import copies_per_class
from cdt.config import ROOT, get_experiment, load_yaml
from cdt.data import load_manifest
from cdt.metrics import compute_metrics, expected_calibration_error
from cdt.models_classic import (
    _grid, _inner_splits_grouped, calibrate_to_half, f1macro_threshold,
    fit_predict_nested, make_pipeline, youden_threshold,
)
from cdt.splits import iter_folds, make_outer_splits

_DATA: dict[str, dict] = {}


def _load_arm_tables(exp_id: str, perm_cache: bool = False) -> dict:
    exp = get_experiment(exp_id)
    m = load_manifest(verify=False)
    ids = list(m["image_id"])
    size_cnn = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]

    if exp.kol == "H":
        from cdt.features_handcrafted import feature_table
        X_orig = feature_table(ids, tuple(exp.ozellik.split("+")), roi=exp.roi)
        p = ROOT / "runs" / "cache" / (f"perm_aug_v2_{exp.augment}_{exp.roi}.parquet" if perm_cache
                                      else f"aug_v2_{exp.augment}_{exp.roi}.parquet")
        X_aug = pd.read_parquet(p)[X_orig.columns] if exp.augment != "A0" else None
    elif exp.kol == "F":
        from cdt.features_deep import build_feature_matrix
        X_orig = build_feature_matrix(ids, exp.ozellik, exp.preprocess, exp.roi, size_cnn)
        bb = exp.ozellik.split("+")[0]
        p = ROOT / "runs" / "cache" / (
            f"perm_emb_{bb}_{exp.preprocess}_{size_cnn}_{exp.roi}_{exp.augment}.parquet" if perm_cache
            else f"emb_{bb}_{exp.preprocess}_{size_cnn}_{exp.roi}_{exp.augment}.parquet"
        )
        X_aug = pd.read_parquet(p)[X_orig.columns] if exp.augment != "A0" else None
    else:
        raise ValueError(exp_id)

    imb = exp.dengesizlik if exp.dengesizlik and exp.dengesizlik != "yok" else "class_weight"
    return {"exp": exp, "X_orig": X_orig, "X_aug": X_aug, "imb": imb}


def _build_train_matrix(bundle: dict, tr_ids: list[str], y_tr_orig: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    X_orig, X_aug, exp = bundle["X_orig"], bundle["X_aug"], bundle["exp"]
    inv = X_orig.isna().all(axis=1)
    ok_pairs = [(iid, int(yy)) for iid, yy in zip(tr_ids, y_tr_orig) if not inv[iid]]
    ok_ids = [p[0] for p in ok_pairs]
    y_vec = np.array([p[1] for p in ok_pairs], dtype=int)
    X_tr = X_orig.loc[ok_ids]
    if X_aug is not None:
        heavy = exp.augment.endswith("_heavy")
        keys, ya = [], []
        for iid, lbl in ok_pairs:
            for k in range(copies_per_class(lbl, heavy=heavy)):
                key = f"{iid}#{k}"
                if key in X_aug.index:
                    keys.append(key)
                    ya.append(lbl)
        if keys:
            X_tr = pd.concat([X_tr, X_aug.loc[keys]])
            y_vec = np.concatenate([y_vec, np.array(ya, dtype=int)])
    return X_tr, y_vec


def _fit_predict_with_train(X_tr: pd.DataFrame, y_tr: np.ndarray, X_orig_tr: pd.DataFrame,
                            X_te: pd.DataFrame, model: str, seed: int, imbalance: str):
    use_youden = "+youden" in imbalance or imbalance == "youden"
    use_f1macro = "+f1macro" in imbalance or imbalance == "f1macro"
    grid = _grid(model)
    folds = _inner_splits_grouped(X_tr, y_tr, 4, seed)
    proto = make_pipeline(model, imbalance, seed=seed)
    cands = list(ParameterGrid(grid)) if grid else [{}]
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
        p_te = final_pipe.predict_proba(X_te)[:, 1]
        p_tr = final_pipe.predict_proba(X_orig_tr)[:, 1]

    if use_f1macro and best_oof_y is not None:
        thr = f1macro_threshold(best_oof_y, best_oof_p)
        p_te = calibrate_to_half(p_te, thr)
        p_tr = calibrate_to_half(p_tr, thr)
    elif use_youden and best_oof_y is not None:
        thr = youden_threshold(best_oof_y, best_oof_p)
        p_te = calibrate_to_half(p_te, thr)
        p_tr = calibrate_to_half(p_tr, thr)
    return p_tr, p_te


def _worker_fold(args):
    eid, tag, fold, tr, y_tr_orig, te, seed = args
    b = _DATA[eid]
    X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]
    X_tr, y_tr = _build_train_matrix(b, tr, y_tr_orig)
    inv = X_orig.isna().all(axis=1)
    ok_tr = [i for i in tr if not inv[i]]
    ok_te = [i for i in te if not inv[i]]
    p_tr, p_te = _fit_predict_with_train(X_tr, y_tr, X_orig.loc[ok_tr], X_orig.loc[ok_te], exp.model, seed, imb)
    return eid, tag, fold, ok_tr, p_tr, ok_te, p_te


def _worker_perm(args):
    eid, perm_idx, folds_spec, all_ids, y_perm, base_seed = args
    b = _DATA[f"perm_{eid}"]
    X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]
    y_map = dict(zip(all_ids, y_perm.tolist()))
    oof_p = np.full(len(all_ids), 0.5)
    pos_map = {i: idx for idx, i in enumerate(all_ids)}
    for fold_idx, tr_ids, te_ids in folds_spec:
        y_tr_orig = np.array([y_map[i] for i in tr_ids], dtype=int)
        X_tr, y_tr = _build_train_matrix(b, tr_ids, y_tr_orig)
        inv = X_orig.isna().all(axis=1)
        ok_te = [i for i in te_ids if not inv[i]]
        p_te, _ = fit_predict_nested(
            X_tr, y_tr, X_orig.loc[ok_te], exp.model, _grid(exp.model),
            seed=base_seed + fold_idx, imbalance=imb,
        )
        for iid, prob in zip(ok_te, p_te):
            oof_p[pos_map[iid]] = float(prob)
    return eid, perm_idx, float(roc_auc_score(y_perm, oof_p))


def _section1_f1_confusion() -> list[str]:
    arms = [
        "K0", "K1", "H1", "H13", "H14", "H15",
        "F1", "F17", "F18", "F22", "F24", "F25", "F26", "F28", "F29", "F31", "F32", "F33",
        "E4", "E5", "E6", "E7",
    ]
    lines = [
        "## 1. Tüm Kollar için `F1 (DEHB)`, `F1-Makro`, Kalibrasyon ve Karışıklık Matrisleri (`splits_v1`)",
        "",
        "> `Ort. CM`: 10 tekrarın tekrar-başına karışıklık matrisi ortalaması `(TN / FP / FN / TP)`. `49-Görüntü CM`: her görüntü için 10 tekrar ortalaması olasılığın `0.5` eşiğindeki karışıklık matrisi (parantez içinde 49-görüntü `F1_DEHB` / `F1_Makro`).",
        "",
        "| Kol | AUC | BA | MCC | `F1 (DEHB)` | `F1-Makro` | Sens | Spec | Brier / ECE | Ort. CM (`TN/FP/FN/TP`) | 49-Görüntü CM (`TN/FP/FN/TP`) & 49-g `F1d/F1m` |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eid in arms:
        cands = sorted((ROOT / "runs").glob(f"*_{eid}_splits_v1"))
        if not cands:
            continue
        pred = pd.read_csv(cands[-1] / "predictions.csv")
        ms = [compute_metrics(g["y_true"], g["y_prob"]) for _, g in pred.groupby("repeat")]
        avg = lambda k: float(np.mean([m[k] for m in ms]))
        ece = float(np.mean([expected_calibration_error(g["y_true"], g["y_prob"], n_bins=5) for _, g in pred.groupby("repeat")]))
        mp = pred.groupby("image_id").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
        m49 = compute_metrics(mp["y_true"], mp["y_prob"])
        lines.append(
            f"| `{eid}` | {avg('auc'):.3f} | {avg('bal_acc'):.3f} | {avg('mcc'):.3f} "
            f"| **{avg('f1_dehb'):.3f}** | **{avg('f1_macro'):.3f}** | {avg('sensitivity'):.2f} | {avg('specificity'):.2f} "
            f"| {avg('brier'):.3f} / {ece:.3f} "
            f"| {avg('tn'):.1f} / {avg('fp'):.1f} / {avg('fn'):.1f} / {avg('tp'):.1f} "
            f"| {m49['tn']} / {m49['fp']} / {m49['fn']} / {m49['tp']} ({m49['f1_dehb']:.3f} / {m49['f1_macro']:.3f}) |"
        )
    lines.append("")
    return lines


def _section2_new_arms_audit(manifest: pd.DataFrame, splits_v1: pd.DataFrame,
                             pool: ProcessPoolExecutor) -> list[str]:
    arms = ["H15", "F31", "F32", "F33"]
    labels = manifest.set_index("image_id")["label"]
    ev = load_yaml("configs/eval.yaml")

    # 2a: Train vs OOF gap (ilk 5 tekrar = 25 fold)
    tasks_gap = [
        (eid, rep, fold, tr, labels[tr].to_numpy(), te, int(ev["seed"]) + 1000 * rep + fold)
        for eid in arms
        for rep, fold, tr, te in iter_folds(splits_v1, manifest, range(5))
    ]
    tr_aucs: dict[str, list[float]] = {e: [] for e in arms}
    oof5: dict[tuple[str, int], dict[str, float]] = {(e, r): {} for e in arms for r in range(5)}
    for eid, rep, _, ok_tr, p_tr, ok_te, p_te in pool.map(_worker_fold, tasks_gap):
        yt = labels[ok_tr].to_numpy()
        if len(np.unique(yt)) == 2:
            tr_aucs[eid].append(float(roc_auc_score(yt, p_tr)))
        for iid, pr in zip(ok_te, p_te):
            oof5[(eid, rep)][iid] = float(pr)

    lines = [
        "## 2. Yeni Anti-Overfit `F1` Kolları Doğrulaması (`H15`, `F31`, `F32`, `F33`, `E7`)",
        "",
        "### 2a. Genelleme Açığı (`Train AUC − OOF AUC`, ilk 5 tekrar = 25 dış fold)",
        "",
        "| Kol | Train AUC | OOF AUC (5 tek.) | Açık (`Train − OOF`) |",
        "|---|---|---|---|",
    ]
    for eid in arms:
        tr_m = float(np.mean(tr_aucs[eid]))
        rep_a = [
            float(roc_auc_score(labels[list(oof5[(eid, r)].keys())].to_numpy(), list(oof5[(eid, r)].values())))
            for r in range(5)
        ]
        oof_m = float(np.mean(rep_a))
        lines.append(f"| `{eid}` | {tr_m:.3f} | {oof_m:.3f} | {tr_m - oof_m:+.3f} |")

    # 2b: 3 Taze Tohumlu CV (777, 1337, 2027; her biri 2 tekrar = 6 tekrar = 30 fold)
    seeds = [777, 1337, 2027]
    tasks_fresh = []
    for s in seeds:
        sp_s = make_outer_splits(manifest, n_splits=5, n_repeats=2, seed=s)
        for eid in arms:
            for rep, fold, tr, te in iter_folds(sp_s, manifest, range(2)):
                tasks_fresh.append((eid, (s, rep), fold, tr, labels[tr].to_numpy(), te, s + 1000 * rep + fold))
    oof_f: dict[tuple[str, int, int], dict[str, float]] = {(e, s, r): {} for e in arms for s in seeds for r in range(2)}
    for eid, (s, rep), _, _, _, ok_te, p_te in pool.map(_worker_fold, tasks_fresh):
        for iid, pr in zip(ok_te, p_te):
            oof_f[(eid, s, rep)][iid] = float(pr)

    lines += [
        "",
        "### 2b. Görünmemiş 3 Taze Tohumlu CV (`seed=777, 1337, 2027`, toplam 6 tekrar = 30 dış fold)",
        "",
        "| Kol / Topluluk | Taze AUC | Taze `F1 (DEHB)` | Taze `F1-Makro` | Taze MCC |",
        "|---|---|---|---|---|",
    ]
    for eid in arms:
        ms = [
            compute_metrics(labels[list(oof_f[(eid, s, r)].keys())].to_numpy(), list(oof_f[(eid, s, r)].values()))
            for s in seeds for r in range(2)
        ]
        lines.append(
            f"| `{eid}` | {np.mean([m['auc'] for m in ms]):.3f} ± {np.std([m['auc'] for m in ms], ddof=1):.3f} "
            f"| {np.mean([m['f1_dehb'] for m in ms]):.3f} | {np.mean([m['f1_macro'] for m in ms]):.3f} | {np.mean([m['mcc'] for m in ms]):.3f} |"
        )
    # E7 on fresh seeds
    e7_ms = []
    for s in seeds:
        for r in range(2):
            ids_r = list(oof_f[(arms[0], s, r)].keys())
            p_r = [float(np.mean([oof_f[(eid, s, r)][i] for eid in arms])) for i in ids_r]
            e7_ms.append(compute_metrics(labels[ids_r].to_numpy(), p_r))
    lines.append(
        f"| `E7` (`H15|F31|F32|F33`) | {np.mean([m['auc'] for m in e7_ms]):.3f} ± {np.std([m['auc'] for m in e7_ms], ddof=1):.3f} "
        f"| {np.mean([m['f1_dehb'] for m in e7_ms]):.3f} | {np.mean([m['f1_macro'] for m in e7_ms]):.3f} | {np.mean([m['mcc'] for m in e7_ms]):.3f} |"
    )

    # 2c: Cross-session (20220103 <-> 20220309)
    sess = manifest["session"].astype(str)
    s_jan_all = list(manifest.loc[sess == "20220103", "image_id"])
    s_mar_neg = list(manifest.loc[(sess == "20220309") & (manifest["label"] == 0), "image_id"])
    s_jan_pos = list(manifest.loc[(sess == "20220103") & (manifest["label"] == 1), "image_id"])
    s_jan_neg = list(manifest.loc[(sess == "20220103") & (manifest["label"] == 0), "image_id"])
    lines += [
        "",
        "### 2c. Oturumlar Arası (`Cross-Session 20220103 ↔ 20220309`) Özgüllük",
        "",
        "| Kol | Yön A Özgüllük (`20220309`) | Yön A ort. `p(DEHB)` | Yön B Özgüllük (`20220103`) | Yön B ort. `p(DEHB)` |",
        "|---|---|---|---|---|",
    ]
    for eid in arms:
        b = _DATA[eid]
        X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]
        Xa, ya = _build_train_matrix(b, s_jan_all, labels[s_jan_all].to_numpy())
        pa, _ = fit_predict_nested(Xa, ya, X_orig.loc[s_mar_neg], exp.model, _grid(exp.model), seed=42, imbalance=imb)
        tr_b = s_jan_pos + s_mar_neg
        Xb, yb = _build_train_matrix(b, tr_b, labels[tr_b].to_numpy())
        pb, _ = fit_predict_nested(Xb, yb, X_orig.loc[s_jan_neg], exp.model, _grid(exp.model), seed=43, imbalance=imb)
        lines.append(
            f"| `{eid}` | {int((pa < 0.5).sum())}/5 (%{(pa < 0.5).mean() * 100:.0f}) | {np.mean(pa):.3f} "
            f"| {int((pb < 0.5).sum())}/5 (%{(pb < 0.5).mean() * 100:.0f}) | {np.mean(pb):.3f} |"
        )

    # 2d: Full-pipeline label permutation test (n_perm=50 on F31 and F33)
    perm_arms = ["F31", "F33"]
    all_ids = list(manifest["image_id"])
    y_true = manifest["label"].to_numpy(dtype=int)
    folds_spec = [(fold, tr, te) for _, fold, tr, te in iter_folds(splits_v1, manifest, [0])]
    tasks_perm = []
    for eid in perm_arms:
        tasks_perm.append((eid, -1, folds_spec, all_ids, y_true, int(ev["seed"])))
        for p_idx in range(50):
            y_p = np.random.default_rng(10000 + p_idx).permutation(y_true)
            tasks_perm.append((eid, p_idx, folds_spec, all_ids, y_p, int(ev["seed"]) + 100 + p_idx))
    obs_p: dict[str, float] = {}
    null_p: dict[str, list[float]] = {e: [] for e in perm_arms}
    for eid, p_idx, auc in pool.map(_worker_perm, tasks_perm):
        if p_idx == -1:
            obs_p[eid] = auc
        else:
            null_p[eid].append(auc)

    lines += [
        "",
        "### 2d. Tam Boru Hattı Etiket Permütasyon Testi (`n_perm=50`, `splits_v1` tekrar 0)",
        "",
        "| Kol | Gözlenen Tekrar-0 AUC | Sıfır Hipotezi (`null` ort ± SS) | Ampirik `p` değeri | Yorum |",
        "|---|---|---|---|---|",
    ]
    for eid in perm_arms:
        na = np.asarray(null_p[eid], dtype=float)
        obs = obs_p[eid]
        pval = (1.0 + float(np.sum(na >= obs))) / (1.0 + len(na))
        verdict = "Sızıntı yok (`null≈0.50`)" if abs(float(na.mean()) - 0.5) <= 0.05 else "SIZINTI ŞÜPHESİ"
        lines.append(f"| `{eid}` | {obs:.3f} | {na.mean():.3f} ± {na.std(ddof=1):.3f} | {pval:.4f} | {verdict} |")
    lines.append("")
    return lines


def main() -> None:
    t0 = time.perf_counter()
    manifest = load_manifest(verify=False)
    splits_v1 = pd.read_csv(ROOT / load_yaml("configs/data.yaml")["splits"])

    for eid in ["H15", "F31", "F32", "F33"]:
        _DATA[eid] = _load_arm_tables(eid, perm_cache=False)
    for eid in ["F31", "F33"]:
        _DATA[f"perm_{eid}"] = _load_arm_tables(eid, perm_cache=True)

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as pool:
        s1 = _section1_f1_confusion()
        s2 = _section2_new_arms_audit(manifest, splits_v1, pool)

    header = [
        "# F1 Skorları, Karışıklık Matrisleri ve Aşırı Öğrenme Karşıtı İyileştirme Raporu",
        "",
        f"> [!NOTE]\n> Tarih: {dt.date.today():%d.%m.%Y} | Süre: **{time.perf_counter() - t0:.1f} sn**. Sistem tanı koymaz; karar destek skorları üretir. Referans çoğunluk sınıfı (`K0`): `F1 (DEHB) = 0.886`, `F1-Makro = 0.443`.",
        "",
    ]
    out_text = "\n".join(header + s1 + s2)
    out_path = ROOT / "docs" / "raporlar" / "f1_ve_karisiklik_matrisi.md"
    out_path.write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()
