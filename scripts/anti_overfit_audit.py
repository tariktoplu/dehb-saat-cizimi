"""Altılı aşırı öğrenme (anti-overfitting) ve sızıntı denetim betiği.

1. Genelleme açığı (Train vs OOF AUC) ve kalibrasyon (Brier, ECE)
2. Leave-Pair-Out CV (LPOCV)
3. Oturumlar arası (Cross-Session 20220103 <-> 20220309) genelleme testi
4. Görünmemiş taze tohumlu CV (777, 1337, 2027) ve Çift-İç-İçe Seçim Yanlılığı (Winner's Curse)
5. Algısal dHash + DenseNet121 kosinüs yakın-kopya ve ardışık çekim denetimi
6. Tam boru hattı etiket permütasyon testi (n_perm=100)

Ham görüntüleri görsel olarak açmaz; yalnızca önbellekteki/sayısal çıktılarla çalışır.
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import time
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

from cdt.augment import copies_per_class
from cdt.config import ROOT, get_experiment, load_yaml
from cdt.data import load_manifest
from cdt.metrics import expected_calibration_error
from cdt.models_classic import (
    BLIND, _grid, _inner_splits_grouped, blind_table, calibrate_to_half,
    fit_predict_nested, make_pipeline, youden_threshold,
)
from cdt.predict_utils import load_crop
from cdt.splits import iter_folds, make_outer_splits

# Paylaşılan işçi veri önbelleği (fork ile salt okunur devralınır, torch içermediğinden güvenlidir)
_DATA: dict[str, dict] = {}


def _load_arm_tables(exp_id: str, perm_cache: bool = False) -> dict:
    exp = get_experiment(exp_id)
    if exp.kol == "K" and exp.ozellik == "blind":
        X_orig = blind_table()[BLIND].copy()
        return {"exp": exp, "X_orig": X_orig, "X_aug": None, "imb": "class_weight"}

    m = load_manifest(verify=False)
    ids = list(m["image_id"])
    size_cnn = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]

    if exp.kol == "H":
        from cdt.features_handcrafted import feature_table
        groups = tuple(exp.ozellik.split("+"))
        X_orig = feature_table(ids, groups, roi=exp.roi)
    elif exp.kol == "F":
        from cdt.features_deep import build_feature_matrix
        X_orig = build_feature_matrix(ids, exp.ozellik, exp.preprocess, exp.roi, size_cnn)
    else:
        raise ValueError(f"Desteklenmeyen kol: {exp_id}")

    X_aug = None
    if exp.augment != "A0":
        if exp.kol == "H":
            p = ROOT / "runs" / "cache" / (f"perm_aug_v2_{exp.augment}_{exp.roi}.parquet" if perm_cache
                                          else f"aug_v2_{exp.augment}_{exp.roi}.parquet")
            X_aug = pd.read_parquet(p)[X_orig.columns]
        else:
            parts = exp.ozellik.split("+")
            bb_parts = [pt.replace("_tta", "") for pt in parts if pt not in ("geo", "tex")]
            hand_parts = [pt for pt in parts if pt in ("geo", "tex")]
            blocks = []
            for bb in bb_parts:
                p = ROOT / "runs" / "cache" / (
                    f"perm_emb_{bb}_{exp.preprocess}_{size_cnn}_{exp.roi}_{exp.augment}.parquet" if perm_cache
                    else f"emb_{bb}_{exp.preprocess}_{size_cnn}_{exp.roi}_{exp.augment}.parquet"
                )
                df_b = pd.read_parquet(p)
                if len(bb_parts) > 1:
                    df_b = df_b.add_prefix(f"{bb}_")
                blocks.append(df_b)
            if hand_parts:
                hp = ROOT / "runs" / "cache" / (f"perm_aug_v2_{exp.augment}_{exp.roi}.parquet" if perm_cache
                                               else f"aug_v2_{exp.augment}_{exp.roi}.parquet")
                df_h = pd.read_parquet(hp)
                keep_h = [c for c in df_h.columns if ("geo" in hand_parts and c.startswith("geo_"))
                          or ("tex" in hand_parts and (c.startswith("tex_") or c.startswith("hog_")))]
                blocks.append(df_h[keep_h])
            X_aug = (pd.concat(blocks, axis=1) if len(blocks) > 1 else blocks[0])[X_orig.columns]

    imb = exp.dengesizlik if exp.dengesizlik and exp.dengesizlik != "yok" else "class_weight"
    return {"exp": exp, "X_orig": X_orig, "X_aug": X_aug, "imb": imb}


def _ensure_perm_caches(arm_ids: list[str]) -> None:
    """Permütasyon testinde üretim önbelleklerine dokunmamak için tüm 49 görüntüye 16 kopyalık
    ayrı permütasyon önbellekleri hazırlar."""
    from cdt.augment import augmented_feature_rows
    from cdt.features_deep import aug_embedding_table

    m = load_manifest(verify=False)
    fake_zero = pd.DataFrame({"image_id": m["image_id"], "label": 0})
    size_cnn = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]

    need_hand: set[tuple[str, str]] = set()
    need_emb: set[tuple[str, str, str, str]] = set()
    for eid in arm_ids:
        exp = get_experiment(eid)
        if exp.augment == "A0":
            continue
        if exp.kol == "H":
            need_hand.add((exp.augment, exp.roi))
        elif exp.kol == "F":
            need_emb.add((exp.ozellik.split("+")[0], exp.preprocess, exp.roi, exp.augment))

    for aug, roi in sorted(need_hand):
        out_p = ROOT / "runs" / "cache" / f"perm_aug_v2_{aug}_{roi}.parquet"
        if out_p.exists() and len(pd.read_parquet(out_p)) >= len(m) * 16:
            continue
        orig_p = ROOT / "runs" / "cache" / f"aug_v2_{aug}_{roi}.parquet"
        if orig_p.exists() and not out_p.exists():
            pd.read_parquet(orig_p).to_parquet(out_p)
        augmented_feature_rows(fake_zero, aug, roi, 42, cache=out_p)

    for bb, pre, roi, aug in sorted(need_emb):
        out_p = ROOT / "runs" / "cache" / f"perm_emb_{bb}_{pre}_{size_cnn}_{roi}_{aug}.parquet"
        if out_p.exists() and len(pd.read_parquet(out_p)) >= len(m) * 16:
            continue
        prod_p = ROOT / "runs" / "cache" / f"emb_{bb}_{pre}_{size_cnn}_{roi}_{aug}.parquet"
        # Mevcut üretim önbelleğini kopyala ve sadece eksik (DEHB -> 0 permütasyonlu #4..#15) satırları doldur
        from cdt.features_deep import _embed_cached
        from cdt.augment import _image_seed, augment_n
        from cdt.preprocess import preprocess
        pcfg = load_yaml("configs/preprocess.yaml")
        if prod_p.exists() and not out_p.exists():
            pd.read_parquet(prod_p).to_parquet(out_p)
        keys = [f"{iid}#{k}" for iid in m["image_id"] for k in range(16)]
        cache_dict: dict[str, list[np.ndarray]] = {}

        def loader(key: str):
            iid, k = key.split("#")
            if iid not in cache_dict:
                cache_dict[iid] = augment_n(load_crop(iid, roi), aug, 16, _image_seed(iid, aug))
            res = preprocess(cache_dict[iid][int(k)], pre, size_cnn, pcfg)
            return res.image if res.valid else None

        _embed_cached(keys, loader, bb, out_p)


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
            n = copies_per_class(lbl, heavy=heavy)
            for k in range(n):
                key = f"{iid}#{k}"
                if key in X_aug.index:
                    keys.append(key)
                    ya.append(lbl)
        if keys:
            X_tr = pd.concat([X_tr, X_aug.loc[keys]])
            y_vec = np.concatenate([y_vec, np.array(ya, dtype=int)])
    return X_tr, y_vec


def _fit_predict_with_train_score(X_tr: pd.DataFrame, y_tr: np.ndarray, X_orig_tr: pd.DataFrame,
                                  X_te: pd.DataFrame, model: str, seed: int, imbalance: str):
    """Dış fold üzerinde hem orijinal eğitim Train AUC'sini hem dış test tahminini ve iç-CV skorunu döndürür."""
    use_youden = "+youden" in imbalance or imbalance == "youden"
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
        p_tr_orig = final_pipe.predict_proba(X_orig_tr)[:, 1]

    if use_youden and best_oof_y is not None:
        thr = youden_threshold(best_oof_y, best_oof_p)
        p_te = calibrate_to_half(p_te, thr)
        p_tr_orig = calibrate_to_half(p_tr_orig, thr)
    return p_tr_orig, p_te, best_auc


def _worker_outer_fold(args):
    exp_id, rep, fold, tr_ids, y_tr_orig, te_ids, seed, perm_mode = args
    key = f"perm_{exp_id}" if perm_mode else exp_id
    b = _DATA[key]
    X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]
    X_tr, y_tr = _build_train_matrix(b, tr_ids, y_tr_orig)
    inv = X_orig.isna().all(axis=1)
    ok_tr = [i for i in tr_ids if not inv[i]]
    ok_te = [i for i in te_ids if not inv[i]]
    p_tr_orig, p_te, inner_auc = _fit_predict_with_train_score(
        X_tr, y_tr, X_orig.loc[ok_tr], X_orig.loc[ok_te], exp.model, seed, imb
    )
    return exp_id, rep, fold, ok_tr, p_tr_orig, ok_te, p_te, inner_auc


def _worker_lpo_pair(args):
    exp_id, pair_idx, pos_id, neg_id, all_ids, labels_dict, seed = args
    b = _DATA[exp_id]
    X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]
    tr_ids = [i for i in all_ids if i not in (pos_id, neg_id)]
    y_tr_orig = np.array([labels_dict[i] for i in tr_ids], dtype=int)
    X_tr, y_tr = _build_train_matrix(b, tr_ids, y_tr_orig)
    p_pair, _ = fit_predict_nested(
        X_tr, y_tr, X_orig.loc[[pos_id, neg_id]], exp.model, _grid(exp.model),
        seed=seed, imbalance=imb,
    )
    return exp_id, pair_idx, float(p_pair[0]), float(p_pair[1])


def _worker_perm_rep(args):
    exp_id, perm_idx, folds_spec, all_ids, y_perm, base_seed = args
    b = _DATA[f"perm_{exp_id}"]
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
    return exp_id, perm_idx, float(roc_auc_score(y_perm, oof_p))


def _section1_gap_calibration(manifest: pd.DataFrame, splits: pd.DataFrame, pool: ProcessPoolExecutor) -> list[str]:
    print("[1/6] Genelleme açığı (Train vs OOF AUC) ve kalibrasyon (Brier, ECE)...", flush=True)
    arms = ["H1", "H13", "H14", "F1", "F17", "F25", "F26", "F28", "F29", "F30"]
    labels = manifest.set_index("image_id")["label"]
    ev = load_yaml("configs/eval.yaml")

    n_reps = {e: (3 if e in ("H13", "H14") else 5) for e in arms}
    tasks = []
    for eid in arms:
        for rep, fold, tr, te in iter_folds(splits, manifest, range(n_reps[eid])):
            tasks.append((eid, rep, fold, tr, labels[tr].to_numpy(), te, int(ev["seed"]) + 1000 * rep + fold, False))

    fold_train_aucs: dict[str, list[float]] = {e: [] for e in arms}
    oof_preds: dict[tuple[str, int], dict[str, float]] = {(e, r): {} for e in arms for r in range(n_reps[e])}
    for eid, rep, fold, ok_tr, p_tr, ok_te, p_te, _ in pool.map(_worker_outer_fold, tasks):
        y_tr_f = labels[ok_tr].to_numpy()
        if len(np.unique(y_tr_f)) == 2:
            fold_train_aucs[eid].append(float(roc_auc_score(y_tr_f, p_tr)))
        for iid, pr in zip(ok_te, p_te):
            oof_preds[(eid, rep)][iid] = float(pr)

    # Brier ve ECE tüm 10 tekrarlık predictions.csv üzerinden (E4/E5/E6 dahil)
    calib_rows = {}
    for eid in arms + ["E4", "E5", "E6"]:
        cands = sorted((ROOT / "runs").glob(f"*_{eid}_splits_v1"))
        if not cands:
            continue
        df = pd.read_csv(cands[-1] / "predictions.csv")
        bs = [brier_score_loss(g["y_true"], g["y_prob"]) for _, g in df.groupby("repeat")]
        ec = [expected_calibration_error(g["y_true"], g["y_prob"], n_bins=5) for _, g in df.groupby("repeat")]
        aucs = [roc_auc_score(g["y_true"], g["y_prob"]) for _, g in df.groupby("repeat")]
        calib_rows[eid] = (float(np.mean(aucs)), float(np.mean(bs)), float(np.mean(ec)))

    lines = [
        "## 1. Genelleme Açığı (`Train AUC − OOF AUC`) ve Kalibrasyon (`Brier`, `ECE`)",
        "",
        "> `Train AUC`, her dış fold'da seçilen nihai boru hattının yalnızca **orijinal (artırılmamış)** eğitim görüntüleri üzerindeki başarısıdır (RF kolları `H13`/`H14` ilk 3 tekrar = 15 dış fold; diğer kollar ilk 5 tekrar = 25 dış fold). `Brier` ve `ECE (5 dilim)` tüm 10 tekrarın `predictions.csv` dosyalarından hesaplanmıştır.",
        "",
        "| Kol | Train AUC (ort.) | OOF AUC (3/5 tek.) | Açık (`Train − OOF`) | OOF AUC (10 tek.) | Brier | ECE (5 dilim) |",
        "|---|---|---|---|---|---|---|",
    ]
    for eid in arms:
        tr_m = float(np.mean(fold_train_aucs[eid]))
        rep_aucs = []
        for rep in range(n_reps[eid]):
            pmap = oof_preds[(eid, rep)]
            ids_r = list(pmap.keys())
            rep_aucs.append(float(roc_auc_score(labels[ids_r].to_numpy(), [pmap[i] for i in ids_r])))
        oof_k = float(np.mean(rep_aucs))
        gap = tr_m - oof_k
        auc10, brier, ece = calib_rows[eid]
        lines.append(f"| `{eid}` | {tr_m:.3f} | {oof_k:.3f} | {gap:+.3f} | {auc10:.3f} | {brier:.3f} | {ece:.3f} |")

    for eid in ["E4", "E5", "E6"]:
        auc10, brier, ece = calib_rows[eid]
        lines.append(f"| `{eid}` (topluluk) | — | — | — | {auc10:.3f} | {brier:.3f} | {ece:.3f} |")
    lines.append("")
    return lines


def _section2_lpocv(manifest: pd.DataFrame, pool: ProcessPoolExecutor) -> list[str]:
    print("[2/6] Leave-Pair-Out Cross-Validation (LPOCV)...", flush=True)
    all_ids = list(manifest["image_id"])
    labels_dict = dict(zip(manifest["image_id"], manifest["label"].astype(int)))
    pos_ids = sorted([i for i, y in labels_dict.items() if y == 1])
    neg_ids = sorted([i for i, y in labels_dict.items() if y == 0])

    # Tam 390 çift
    all_pairs = [(p, n) for n in neg_ids for p in pos_ids]
    # Her sağlam örnek başına 10 rastgele DEHB = 100 dengeli çift (tohum 999); RF için sağlam başına 4 = 40 çift
    rng = np.random.default_rng(999)
    pairs_100, pairs_40 = [], []
    for n in neg_ids:
        chosen = rng.choice(pos_ids, size=10, replace=False)
        for idx_c, p in enumerate(chosen):
            pairs_100.append((str(p), n))
            if idx_c < 4:
                pairs_40.append((str(p), n))

    tasks = []
    for pidx, (p_id, n_id) in enumerate(all_pairs):
        tasks.append(("F29", pidx, p_id, n_id, all_ids, labels_dict, 5000 + pidx))
    for eid in ["F17", "F26", "F28", "F30"]:
        for pidx, (p_id, n_id) in enumerate(pairs_100):
            tasks.append((eid, pidx, p_id, n_id, all_ids, labels_dict, 7000 + pidx))
    for eid in ["H13", "H14"]:
        for pidx, (p_id, n_id) in enumerate(pairs_40):
            tasks.append((eid, pidx, p_id, n_id, all_ids, labels_dict, 8000 + pidx))

    scores: dict[str, list[float]] = {e: [] for e in ["F29", "F17", "F26", "F28", "F30", "H13", "H14"]}
    wins: dict[str, int] = {e: 0 for e in scores}
    for eid, _, p_pos, p_neg in pool.map(_worker_lpo_pair, tasks):
        if p_pos > p_neg:
            scores[eid].append(1.0)
            wins[eid] += 1
        elif p_pos == p_neg:
            scores[eid].append(0.5)
        else:
            scores[eid].append(0.0)

    lines = [
        "## 2. Leave-Pair-Out Cross-Validation (LPOCV)",
        "",
        "> Her çift değerlendirmesinde test edilen `(DEHB, sağlam)` ikilisi ve tüm artırılmış kopyaları eğitimden tamamen çıkarılır (`F29` için tüm `39×10 = 390` çift; doğrusal kollar için sağlam başına 10 eşleştirme = `100` çift; RF kolları `H13`/`H14` için sağlam başına 4 eşleştirme = `40` çift).",
        "",
        "| Kol | Çift Sayısı | LPOCV AUC | Doğru Sıralanan Çift |",
        "|---|---|---|---|",
    ]
    for eid in ["H13", "H14", "F17", "F26", "F28", "F29", "F30"]:
        sc = scores[eid]
        lines.append(f"| `{eid}` | {len(sc)} | {np.mean(sc):.3f} | {wins[eid]}/{len(sc)} |")
    lines.append("")
    return lines


def _section3_cross_session(manifest: pd.DataFrame) -> list[str]:
    print("[3/6] Oturumlar arası (Cross-Session 20220103 <-> 20220309) testi...", flush=True)
    arms = ["K1", "H13", "H14", "F17", "F24", "F25", "F26", "F28", "F29", "F30"]
    sess = manifest["session"].astype(str)
    s_jan_all = list(manifest.loc[sess == "20220103", "image_id"])
    s_mar_neg = list(manifest.loc[(sess == "20220309") & (manifest["label"] == 0), "image_id"])
    s_jan_pos = list(manifest.loc[(sess == "20220103") & (manifest["label"] == 1), "image_id"])
    s_jan_neg = list(manifest.loc[(sess == "20220103") & (manifest["label"] == 0), "image_id"])
    labels = manifest.set_index("image_id")["label"]

    lines = [
        "## 3. Oturumlar Arası (Cross-Session) Sıfır-Zaman-Örtüşmeli Genelleme Testi",
        "",
        "> - **Yön A (`20220103 → 20220309`):** Yalnız `03.01.2022` oturumu (`39 DEHB + 5 sağlam`) ile eğitilip 2 ay sonraki `09.03.2022` oturumundaki `5` sağlam görüntüde test edilir.",
        "> - **Yön B (`DEHB + 20220309 → 20220103 sağlam`):** `39 DEHB` + `5 09.03.2022 sağlam` ile eğitilip DEHB'lerle **aynı gün çekilen** `5 03.01.2022 sağlam` üzerinde test edilir (oturum kısayolu ezberleyen modeller burada çöker).",
        "",
        "| Kol | Yön A Özgüllük (`20220309`) | Yön A ort. `p(DEHB)` | Yön B Özgüllük (`20220103`) | Yön B ort. `p(DEHB)` |",
        "|---|---|---|---|---|",
    ]
    for eid in arms:
        b = _DATA[eid]
        X_orig, exp, imb = b["X_orig"], b["exp"], b["imb"]

        # Yön A
        Xa, ya = _build_train_matrix(b, s_jan_all, labels[s_jan_all].to_numpy())
        pa, _ = fit_predict_nested(Xa, ya, X_orig.loc[s_mar_neg], exp.model, _grid(exp.model), seed=42, imbalance=imb)
        tn_a = int((pa < 0.5).sum())

        # Yön B
        tr_b = s_jan_pos + s_mar_neg
        Xb, yb = _build_train_matrix(b, tr_b, labels[tr_b].to_numpy())
        pb, _ = fit_predict_nested(Xb, yb, X_orig.loc[s_jan_neg], exp.model, _grid(exp.model), seed=43, imbalance=imb)
        tn_b = int((pb < 0.5).sum())

        lines.append(
            f"| `{eid}` | {tn_a}/5 (%{(100 * tn_a / 5):.0f}) | {np.mean(pa):.3f} | {tn_b}/5 (%{(100 * tn_b / 5):.0f}) | {np.mean(pb):.3f} |"
        )
    lines.append("")
    return lines


def _section4_unseen_seeds_and_double_nested(manifest: pd.DataFrame, splits_v1: pd.DataFrame,
                                            pool: ProcessPoolExecutor) -> list[str]:
    print("[4/6] Taze tohumlu CV (777, 1337, 2027) ve Çift-İç-İçe Seçim Yanlılığı...", flush=True)
    labels = manifest.set_index("image_id")["label"]
    ev = load_yaml("configs/eval.yaml")

    # E4, E5, E6 üyelerinin hepsini taze tohumlarda değerlendirelim
    eval_arms = ["H9", "H13", "H14", "F17", "F18", "F22", "F25", "F26", "F28", "F29", "F30"]
    seeds = [777, 1337, 2027]
    n_rep_fresh = 2
    tasks = []
    for s in seeds:
        sp_s = make_outer_splits(manifest, n_splits=5, n_repeats=n_rep_fresh, seed=s)
        for eid in eval_arms:
            for rep, fold, tr, te in iter_folds(sp_s, manifest, range(n_rep_fresh)):
                tasks.append((eid, (s, rep), fold, tr, labels[tr].to_numpy(), te, s + 1000 * rep + fold, False))

    oof: dict[tuple[str, int, int], dict[str, float]] = {
        (e, s, r): {} for e in eval_arms for s in seeds for r in range(n_rep_fresh)
    }
    for eid, (s, rep), fold, _, _, ok_te, p_te, _ in pool.map(_worker_outer_fold, tasks):
        for iid, pr in zip(ok_te, p_te):
            oof[(eid, s, rep)][iid] = float(pr)

    def _fresh_auc(eid: str) -> tuple[float, float]:
        aucs = []
        for s in seeds:
            for r in range(n_rep_fresh):
                pm = oof[(eid, s, r)]
                ids_r = list(pm.keys())
                aucs.append(float(roc_auc_score(labels[ids_r].to_numpy(), [pm[i] for i in ids_r])))
        return float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    def _fresh_ens_auc(members: list[str]) -> tuple[float, float]:
        aucs = []
        for s in seeds:
            for r in range(n_rep_fresh):
                ids_r = list(oof[(members[0], s, r)].keys())
                pm = [float(np.mean([oof[(m_id, s, r)][i] for m_id in members])) for i in ids_r]
                aucs.append(float(roc_auc_score(labels[ids_r].to_numpy(), pm)))
        return float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    lines = [
        "## 4. Görünmemiş Taze Tohumlu CV (`seed=777, 1337, 2027`) ve Çift-İç-İçe Seçim Yanlılığı",
        "",
        "### 4a. 3 Taze Tohum (her biri 2 tekrar, toplam 6 tekrar = 30 dış fold) üzerinde AUC",
        "",
        "| Kol / Topluluk | Taze Tohum AUC (ort ± SS) |",
        "|---|---|",
    ]
    for eid in ["H13", "H14", "F17", "F26", "F28", "F29", "F30"]:
        m_a, sd_a = _fresh_auc(eid)
        lines.append(f"| `{eid}` | {m_a:.3f} ± {sd_a:.3f} |")
    for en_id, mems in [("E4", ["H9", "F17", "F18", "F22"]),
                        ("E5", ["H13", "F17", "F25", "F26"]),
                        ("E6", ["H14", "F28", "F29", "F30"])]:
        m_a, sd_a = _fresh_ens_auc(mems)
        lines.append(f"| `{en_id}` (`{'|'.join(mems)}`) | {m_a:.3f} ± {sd_a:.3f} |")

    # 4b: Double-Nested Selector (splits_v1 ilk 3 tekrar = 15 dış fold)
    cand_pool = ["H13", "H14", "F17", "F25", "F26", "F28", "F29", "F30"]
    dn_tasks = []
    for eid in cand_pool:
        for rep, fold, tr, te in iter_folds(splits_v1, manifest, range(3)):
            dn_tasks.append((eid, rep, fold, tr, labels[tr].to_numpy(), te, int(ev["seed"]) + 1000 * rep + fold, False))

    fold_res: dict[tuple[int, int, str], tuple[float, list[str], np.ndarray]] = {}
    cand_oof: dict[tuple[str, int], dict[str, float]] = {(e, r): {} for e in cand_pool for r in range(3)}
    for eid, rep, fold, _, _, ok_te, p_te, inner_auc in pool.map(_worker_outer_fold, dn_tasks):
        fold_res[(rep, fold, eid)] = (float(inner_auc), ok_te, p_te)
        for iid, pr in zip(ok_te, p_te):
            cand_oof[(eid, rep)][iid] = float(pr)

    dn_oof: dict[int, dict[str, float]] = {r: {} for r in range(3)}
    chosen_counts: dict[str, int] = {e: 0 for e in cand_pool}
    for rep in range(3):
        for fold in range(5):
            best_cand = max(cand_pool, key=lambda e: fold_res[(rep, fold, e)][0])
            chosen_counts[best_cand] += 1
            _, ok_te, p_te = fold_res[(rep, fold, best_cand)]
            for iid, pr in zip(ok_te, p_te):
                dn_oof[rep][iid] = float(pr)

    dn_aucs = []
    for rep in range(3):
        ids_r = list(dn_oof[rep].keys())
        dn_aucs.append(float(roc_auc_score(labels[ids_r].to_numpy(), [dn_oof[rep][i] for i in ids_r])))
    dn_mean, dn_sd = float(np.mean(dn_aucs)), float(np.std(dn_aucs, ddof=1))

    single_aucs = {}
    for e in cand_pool:
        aucs_e = []
        for rep in range(3):
            ids_r = list(cand_oof[(e, rep)].keys())
            aucs_e.append(float(roc_auc_score(labels[ids_r].to_numpy(), [cand_oof[(e, rep)][i] for i in ids_r])))
        single_aucs[e] = float(np.mean(aucs_e))
    best_single_id = max(single_aucs, key=single_aucs.get)
    best_single_auc = single_aucs[best_single_id]
    optimism = best_single_auc - dn_mean

    lines += [
        "",
        "### 4b. Çift-İç-İçe Otomatik Seçici (`Double-Nested Selector`, `splits_v1` tekrar 0–2 = 15 dış fold)",
        "",
        f"- Aday havuzu: `{', '.join(cand_pool)}`",
        f"- En yüksek tekil kol AUC (tekrar 0–2 ort.): **`{best_single_id}` = {best_single_auc:.3f}**",
        f"- Çift-iç-içe otomatik seçici AUC (dokunulmamış dış test): **{dn_mean:.3f} ± {dn_sd:.3f}**",
        f"- **Seçim İyimserliği (`Winner's Curse = max(tekil) − DoubleNested`):** **{optimism:+.3f}**",
        f"- Kat başına seçilme dağılımı: {', '.join(f'`{k}`: {v}/15' for k, v in chosen_counts.items() if v > 0)}",
        "",
    ]
    return lines


def _dhash64(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def _section5_near_duplicates(manifest: pd.DataFrame) -> list[str]:
    print("[5/6] Algısal dHash + DenseNet121 kosinüs yakın-kopya denetimi...", flush=True)
    size_cnn = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]
    emb_path = ROOT / "runs" / "cache" / f"emb_densenet121_P1_{size_cnn}_R0.parquet"
    emb = pd.read_parquet(emb_path).loc[list(manifest["image_id"])].to_numpy(dtype=float)
    emb_n = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    cos_mat = emb_n @ emb_n.T

    hashes = [_dhash64(load_crop(iid, "R0", max_side=1024)) for iid in manifest["image_id"]]
    ids = list(manifest["image_id"])
    labs = list(manifest["label_name"])
    sess = list(manifest["session"].astype(str))
    times_sec = [
        int(str(t)[:2]) * 3600 + int(str(t)[2:4]) * 60 + int(str(t)[4:])
        for t in manifest["capture_time"].astype(str).str.zfill(6)
    ]

    pairs = []
    n_dhash6, n_cos95 = 0, 0
    same_close60, same_far = [], []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            hd = int(np.sum(hashes[i] != hashes[j]))
            cs = float(cos_mat[i, j])
            if hd <= 6:
                n_dhash6 += 1
            if cs > 0.95:
                n_cos95 += 1
            dt_sec = abs(times_sec[i] - times_sec[j]) if sess[i] == sess[j] else None
            if dt_sec is not None:
                if dt_sec < 60:
                    same_close60.append(cs)
                else:
                    same_far.append(cs)
            pairs.append({
                "a": ids[i], "b": ids[j], "la": labs[i], "lb": labs[j],
                "sa": sess[i], "sb": sess[j], "dhash": hd, "cos": cs,
                "dt_sec": dt_sec,
            })

    pairs_sorted = sorted(pairs, key=lambda r: r["cos"], reverse=True)[:5]
    mw_txt = "yetersiz çift"
    if len(same_close60) >= 2 and len(same_far) >= 2:
        stat, pval = mannwhitneyu(same_close60, same_far, alternative="greater")
        mw_txt = (
            f"`<60 sn` çiftler (`n={len(same_close60)}`) ort. cos={np.mean(same_close60):.3f} vs "
            f"`>=60 sn` (`n={len(same_far)}`) ort. cos={np.mean(same_far):.3f} (Mann-Whitney U tek yönlü p={pval:.4f})"
        )

    lines = [
        "## 5. Yakın-Kopya ve Ardışık Çekim (Aynı Çocuk / Çizim Kopyası) Denetimi",
        "",
        f"- Toplam görüntü çifti: **{len(pairs)}** (`49×48/2`).",
        f"- `dHash <= 6` bit mesafeli çift sayısı: **{n_dhash6}**; DenseNet121 `cosine > 0.95` çift sayısı: **{n_cos95}**.",
        f"- Aynı gün zaman kümelemesi: {mw_txt}.",
        "",
        "| Çift A | Çift B | Sınıflar | Oturumlar | dHash (bit/64) | DenseNet121 Kosinüs | Zaman Farkı (sn) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in pairs_sorted:
        dt_s = f"{r['dt_sec']}" if r["dt_sec"] is not None else "farklı gün"
        lines.append(f"| `{r['a']}` | `{r['b']}` | {r['la']}/{r['lb']} | {r['sa']}/{r['sb']} | {r['dhash']} | {r['cos']:.3f} | {dt_s} |")
    lines.append("")
    return lines


def _section6_full_pipeline_perm(manifest: pd.DataFrame, splits_v1: pd.DataFrame,
                                 pool: ProcessPoolExecutor) -> list[str]:
    print("[6/6] Tam boru hattı etiket permütasyon testi (F: n_perm=100, H14: n_perm=30)...", flush=True)
    arms = ["F28", "F29", "F30", "F17", "H14"]
    perm_counts = {"F28": 100, "F29": 100, "F30": 100, "F17": 100, "H14": 30}
    all_ids = list(manifest["image_id"])
    y_true = manifest["label"].to_numpy(dtype=int)
    ev = load_yaml("configs/eval.yaml")
    folds_spec = [(fold, tr, te) for _, fold, tr, te in iter_folds(splits_v1, manifest, [0])]

    tasks = []
    # Gözlenen tekrar-0 AUC'si (-1 ile işaretli)
    for eid in arms:
        tasks.append((eid, -1, folds_spec, all_ids, y_true, int(ev["seed"])))
        for p_idx in range(perm_counts[eid]):
            rng = np.random.default_rng(10000 + p_idx)
            y_p = rng.permutation(y_true)
            tasks.append((eid, p_idx, folds_spec, all_ids, y_p, int(ev["seed"]) + 100 + p_idx))

    obs_auc: dict[str, float] = {}
    null_aucs: dict[str, list[float]] = {e: [] for e in arms}
    for eid, p_idx, auc in pool.map(_worker_perm_rep, tasks):
        if p_idx == -1:
            obs_auc[eid] = auc
        else:
            null_aucs[eid].append(auc)

    lines = [
        "## 6. Tam Boru Hattı Etiket Permütasyon Testi (`splits_v1` tekrar 0)",
        "",
        "> Her permütasyonda etiketler **artırma, iç-CV hiperparametre seçimi ve Youden eşiği adımlarının TAMAMINDAN ÖNCE** karıştırılır. Sızıntısız boru hattında sıfır hipotezi ortalaması ≈ `0.50` beklenir.",
        "",
        "| Kol | Permütasyon (`n`) | Gözlenen Tekrar-0 AUC | Sıfır Hipotezi (`null` ort ± SS) | Ampirik `p` değeri | Yorum |",
        "|---|---|---|---|---|---|",
    ]
    for eid in arms:
        na = np.asarray(null_aucs[eid], dtype=float)
        obs = obs_auc[eid]
        pval = (1.0 + float(np.sum(na >= obs))) / (1.0 + len(na))
        verdict = "Sızıntı yok (`null≈0.50`)" if abs(float(na.mean()) - 0.5) <= 0.05 else "SIZINTI ŞÜPHESİ"
        lines.append(f"| `{eid}` | {len(na)} | {obs:.3f} | {na.mean():.3f} ± {na.std(ddof=1):.3f} | {pval:.4f} | {verdict} |")
    lines.append("")
    return lines


def main() -> None:
    t_start = time.perf_counter()
    manifest = load_manifest(verify=False)
    splits_v1 = pd.read_csv(ROOT / load_yaml("configs/data.yaml")["splits"])

    import multiprocessing as mp
    all_arms = ["K1", "H1", "H9", "H13", "H14", "F1", "F17", "F18", "F22", "F24",
                "F25", "F26", "F28", "F29", "F30"]
    perm_arms = ["F28", "F29", "F30", "F17", "H14"]
    # torch yalnızca ayrı spawn alt sürecinde yüklenir; böylece ana süreçte fork kilitlenmez
    p_prep = mp.get_context("spawn").Process(target=_ensure_perm_caches, args=(perm_arms,))
    p_prep.start()
    p_prep.join()
    if p_prep.exitcode != 0:
        raise RuntimeError(f"Permütasyon önbelleği hazırlığı başarısız (kod={p_prep.exitcode})")

    for eid in all_arms:
        _DATA[eid] = _load_arm_tables(eid, perm_cache=False)
    for eid in perm_arms:
        _DATA[f"perm_{eid}"] = _load_arm_tables(eid, perm_cache=True)

    # Fork ile _DATA salt-okunur paylaşılır; torch ana süreçte import edilmediği için kilitlenme olmaz
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as pool:
        s1 = _section1_gap_calibration(manifest, splits_v1, pool)
        s2 = _section2_lpocv(manifest, pool)
        s3 = _section3_cross_session(manifest)
        s4 = _section4_unseen_seeds_and_double_nested(manifest, splits_v1, pool)
        s5 = _section5_near_duplicates(manifest)
        s6 = _section6_full_pipeline_perm(manifest, splits_v1, pool)

    elapsed = time.perf_counter() - t_start
    header = [
        "# Aşırı Öğrenme (Overfitting) ve Sızıntı Denetimi Raporu",
        "",
        f"> [!NOTE]\n> Tarih: {dt.date.today():%d.%m.%Y} | Toplam denetim süresi: **{elapsed:.1f} sn**. Bu sistem tanı koymaz; yalnızca uzman değerlendirmesini destekleyen karar destek aracıdır.",
        "",
    ]
    report = "\n".join(header + s1 + s2 + s3 + s4 + s5 + s6)
    out_path = ROOT / "docs" / "raporlar" / "overfit_denetimi.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()
