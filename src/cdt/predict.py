"""Tek fotoğraf analizi (arayüz ve GPU'suz CPU sunucu API için). Sistem tanı koymaz; uzman değerlendirmesini destekler."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import time
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import yaml

from cdt.config import ROOT, load_yaml
from cdt.data import load_image
from cdt.roi import crop_clock, detect_clock_classic

DISCLAIMER = ("Bu araç tanı koymaz. Çıktı, saat çizimi fotoğrafındaki örüntülere dayanan bir karar destek "
              "skorudur ve yalnızca uzman (çocuk psikiyatrisi / nöropsikoloji) değerlendirmesini desteklemek "
              "amacıyla kullanılabilir. 49 görüntülük küçük bir veriyle geliştirilmiştir; klinik doğrulaması yoktur.")

GEO_LABELS_TR = {
    "geo_ink_ratio": "Mürekkep yoğunluğu",
    "geo_outer_circularity": "Dış çember daireselliği",
    "geo_contour_closure": "Çember kapanma oranı",
    "geo_outer_ellipse_ratio": "Elips eksen oranı",
    "geo_center_offset": "Ağırlık merkezi kayması",
    "geo_quad_imbalance": "Kadran dengesizliği",
    "geo_ul_quad_ratio": "Sol-üst / sağ-üst kadran oranı",
    "geo_n_components": "İç bileşen sayısı (rakam vekili)",
    "geo_max_angular_gap": "En büyük açısal boşluk (°)",
    "geo_digit_angle_cv": "Rakam aralığı düzensizliği (CV)",
    "geo_n_hand_lines": "Tespit edilen ibre sayısı",
    "geo_hand_angle_diff": "Akrep-yelkovan açı farkı (°)",
    "geo_hand_length_ratio": "İbre uzunluk oranı",
    "geo_hand_center_dist": "İbre-merkez uzaklığı",
    "geo_sym_lr": "Sol-sağ simetri",
    "geo_sym_ud": "Üst-alt simetri",
}


@dataclass
class AnalysisResult:
    status: Literal["ok", "analiz_edilemedi"]
    reason: str | None
    prob: float | None
    band: Literal["dusuk", "belirsiz", "yuksek"] | None
    features: dict = field(default_factory=dict)
    crop: np.ndarray | None = None
    heatmap: np.ndarray | None = None
    box: tuple | None = None
    disclaimer: str = DISCLAIMER
    threshold: float = 0.5
    inference_ms: float = 0.0
    detector_used: str = "classic"
    feature_summary: list[dict] = field(default_factory=list)


def band_for(p: float) -> str:
    return "dusuk" if p < 0.4 else ("yuksek" if p > 0.6 else "belirsiz")


def _detect_yolo(img: np.ndarray, weights: Path):
    from cdt.yolo_arms import detect_clock_yolo
    return detect_clock_yolo(img, weights)


def _fail(reason: str, t0: float | None = None, **k) -> AnalysisResult:
    ms = (time.perf_counter() - t0) * 1000.0 if t0 is not None else 0.0
    return AnalysisResult("analiz_edilemedi", reason, None, None, inference_ms=round(ms, 2), **k)


@lru_cache(maxsize=4)
def _load_bundle_cached(model_dir_str: str, mtime: float):
    d = Path(model_dir_str)
    meta = yaml.safe_load((d / "meta.yaml").read_text(encoding="utf-8"))
    bundle = joblib.load(d / "pipeline.joblib")
    return meta, bundle


def _load_bundle(model_dir: Path):
    p = Path(model_dir) / "pipeline.joblib"
    return _load_bundle_cached(str(Path(model_dir).resolve()), p.stat().st_mtime)


def warmup_model(model_dir: Path) -> None:
    """Sunucu başlarken modeli ve kullanılan CNN gövdelerini tek bir boş tensörle ısıtır (cold-start'ı önler)."""
    model_dir = Path(model_dir)
    if not (model_dir / "meta.yaml").exists() or not (model_dir / "pipeline.joblib").exists():
        return
    meta, _ = _load_bundle(model_dir)
    members = meta["members"] if meta["kol"] == "E" else [meta]
    seen_bbs = set()
    for mm in members:
        if mm["kol"] == "F":
            for pt in mm["ozellik"].split("+"):
                bb = pt.replace("_tta", "")
                if bb not in ("geo", "tex") and bb not in seen_bbs:
                    seen_bbs.add(bb)
                    from cdt.features_deep import embed
                    embed([np.full((224, 224, 3), 255, np.uint8)], bb, device="cpu")


def _score_single_member(member_meta: dict, member_bundle: dict, crop: np.ndarray, feats: dict,
                         pcfg: dict, pre_cache: dict, emb_cache: dict, use_tta: bool) -> float:
    from cdt.augment import tta_views
    from cdt.models_classic import calibrate_to_half
    from cdt.preprocess import preprocess

    kol = member_meta["kol"]
    views = tta_views(crop) if use_tta else [crop]
    if kol == "H":
        if not use_tta:
            X = pd.DataFrame([feats]).reindex(columns=member_bundle["columns"])
            p = float(member_bundle["pipeline"].predict_proba(X)[:, 1][0])
        else:
            from cdt.features_handcrafted import compute_image_features
            rows = [compute_image_features(v, pcfg["sizes"]["handcrafted"], pcfg) or feats for v in views]
            X = pd.DataFrame(rows).reindex(columns=member_bundle["columns"])
            p = float(member_bundle["pipeline"].predict_proba(X)[:, 1].mean())
    elif kol == "F":
        from cdt.features_deep import BACKBONES, embed
        size = pcfg["sizes"]["cnn"]
        pre_var = member_meta["preprocess"]
        parts = member_meta["ozellik"].split("+")
        bb_parts = [pt.replace("_tta", "") for pt in parts if pt not in ("geo", "tex")]
        has_hand = any(pt in ("geo", "tex") for pt in parts)
        probs = []
        for vi, v in enumerate(views):
            pre_key = (vi, pre_var, size)
            if pre_key not in pre_cache:
                pr = preprocess(v, pre_var, size, pcfg)
                pre_cache[pre_key] = pr.image
            pre_img = pre_cache[pre_key]
            blocks = []
            for bb in bb_parts:
                ekey = (vi, bb, pre_var, size)
                if ekey not in emb_cache:
                    vec = embed([pre_img], bb, device="cpu")[0]
                    emb_cache[ekey] = vec
                cols = [f"{bb}_emb_{i}" if len(bb_parts) > 1 else f"emb_{i}" for i in range(BACKBONES[bb])]
                blocks.append(pd.DataFrame([emb_cache[ekey]], columns=cols))
            if has_hand:
                if vi == 0:
                    hf = feats
                else:
                    from cdt.features_handcrafted import compute_image_features
                    hf = compute_image_features(v, pcfg["sizes"]["handcrafted"], pcfg) or feats
                blocks.append(pd.DataFrame([hf]))
            X = pd.concat(blocks, axis=1).reindex(columns=member_bundle["columns"])
            probs.append(float(member_bundle["pipeline"].predict_proba(X)[:, 1][0]))
        p = float(np.mean(probs))
    else:
        raise ValueError(f"Arayüz için desteklenmeyen kol: {kol}")

    thr = float(member_meta.get("threshold", 0.5))
    if member_meta.get("calibrated_in_pipeline"):
        return p
    return float(calibrate_to_half(np.array([p]), thr)[0]) if abs(thr - 0.5) > 1e-6 else p


def analyze(image_input: Path | str | np.ndarray, model_dir: Path,
            detector_mode: Literal["auto", "classic"] = "auto", use_tta: bool = False,
            user_box: tuple[float, float, float, float] | None = None) -> AnalysisResult:
    from cdt.features_handcrafted import compute_image_features
    from cdt.preprocess import preprocess

    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    meta, bundle = _load_bundle(model_dir)
    pcfg, rcfg = load_yaml("configs/preprocess.yaml"), load_yaml("configs/roi.yaml")
    img = image_input if isinstance(image_input, np.ndarray) else load_image(Path(image_input))
    gray_mean = float(img.mean())
    if gray_mean < pcfg["dark_mean"]:
        return _fail("cok_koyu", t0)

    box = None
    detector_used = "classic"
    if user_box is not None:
        box = tuple(float(v) for v in user_box)
        detector_used = "user_box"
    else:
        if detector_mode == "auto" and (model_dir / "y0.pt").exists():
            box = _detect_yolo(img, model_dir / "y0.pt")
            if box is not None:
                detector_used = "yolo"
        if box is None:
            box = detect_clock_classic(img, rcfg)
            detector_used = "classic"
    if box is None:
        return _fail("saat_bulunamadi", t0)

    crop = crop_clock(img, box, rcfg["crop_margin"])
    chk = preprocess(crop, "P1", pcfg["sizes"]["cnn"], pcfg)
    if not chk.valid:
        return _fail(chk.reason, t0, crop=crop, box=box, detector_used=detector_used)

    feats = compute_image_features(crop, pcfg["sizes"]["handcrafted"], pcfg) or {}
    pre_cache, emb_cache = {}, {}

    if meta["kol"] == "E":
        member_probs = []
        for m_meta, m_bundle in zip(meta["members"], bundle["members"]):
            member_probs.append(_score_single_member(m_meta, m_bundle, crop, feats, pcfg, pre_cache, emb_cache, use_tta))
        p = float(np.mean(member_probs))
    else:
        p = _score_single_member(meta, bundle, crop, feats, pcfg, pre_cache, emb_cache, use_tta)

    display = {k: v for k, v in feats.items() if k.startswith("geo_")}
    summary = [
        {"key": k.replace("geo_", ""), "label": GEO_LABELS_TR[k],
         "value": None if (v is None or np.isnan(v)) else round(float(v), 3)}
        for k, v in display.items() if k in GEO_LABELS_TR
    ]
    ms = (time.perf_counter() - t0) * 1000.0
    thr = float(meta.get("threshold", 0.5))
    return AnalysisResult(
        "ok", None, p, band_for(p), display, crop, None, box,
        threshold=thr, inference_ms=round(ms, 2), detector_used=detector_used, feature_summary=summary,
    )


def _fit_export_member(exp):
    from cdt.data import load_manifest
    from cdt.models_classic import _grid, fit_predict_nested, make_pipeline

    m = load_manifest(verify=False)
    ids, y = list(m.image_id), m.label.to_numpy()
    if exp.kol == "H":
        from cdt.features_handcrafted import feature_table
        X = feature_table(ids, tuple(exp.ozellik.split("+")), roi=exp.roi)
    elif exp.kol == "F":
        from cdt.features_deep import build_feature_matrix
        size = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]
        X = build_feature_matrix(ids, exp.ozellik, exp.preprocess, exp.roi, size)
    else:
        raise ValueError("Arayüz dışa aktarımı yalnızca H, F ve E kolları için")

    ok = ~X.isna().all(axis=1)
    ok_ids = [i for i, keep in zip(ids, ok) if keep]
    X_tr = X.loc[ok_ids]
    y_tr = y[ok.to_numpy()]

    if exp.augment != "A0":
        train_df = m[m.image_id.isin(ok_ids)][["image_id", "label"]]
        if exp.kol == "H":
            from cdt.augment import augmented_feature_rows
            Xa, ya = augmented_feature_rows(train_df, exp.augment, exp.roi, 42)
            X_tr, y_tr = pd.concat([X_tr, Xa[X_tr.columns]]), np.concatenate([y_tr, ya])
        else:
            from cdt.features_deep import build_aug_matrix
            size = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]
            Xa, ya = build_aug_matrix(train_df, exp.ozellik, exp.preprocess, exp.augment, exp.roi, size, 42)
            X_tr, y_tr = pd.concat([X_tr, Xa[X_tr.columns]]), np.concatenate([y_tr, ya])

    imb = exp.dengesizlik if exp.dengesizlik and exp.dengesizlik != "yok" else "class_weight"
    _, best, thr = fit_predict_nested(X_tr, y_tr, X.loc[ok_ids].iloc[:1], exp.model, _grid(exp.model),
                                      seed=42, imbalance=imb, return_threshold=True)
    pipe = make_pipeline(exp.model, imb, seed=42).set_params(**best).fit(X_tr, y_tr)
    meta = {"exp_id": exp.id, "kol": exp.kol, "preprocess": exp.preprocess, "ozellik": exp.ozellik,
            "roi_train": exp.roi, "model": exp.model, "augment": exp.augment, "dengesizlik": exp.dengesizlik,
            "threshold": float(thr), "calibrated_in_pipeline": False}
    bundle = {"pipeline": pipe, "columns": list(X.columns), "best_params": best}
    return meta, bundle


def export_final_model(exp_id: str, out_dir: Path) -> None:
    """Kazanan H/F/E hattını 49 görüntünün tamamıyla, iç CV'de seçilen ayarlarla yeniden eğitip kaydeder."""
    from cdt.config import get_experiment

    exp = get_experiment(exp_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    if exp.kol == "E":
        member_ids = exp.ozellik.split("|")
        metas, bundles = [], []
        for mid in member_ids:
            m_meta, m_bundle = _fit_export_member(get_experiment(mid))
            metas.append(m_meta)
            bundles.append(m_bundle)
        meta = {"exp_id": exp.id, "kol": "E", "ozellik": exp.ozellik, "threshold": 0.5, "members": metas}
        bundle = {"members": bundles}
    else:
        meta, bundle = _fit_export_member(exp)

    # Güvenlik: joblib (pickle) yalnızca bu projenin export_final_model ile ürettiği yerel model
    # klasöründen yüklenir; dışarıdan gelen dosya yüklenmemelidir.
    joblib.dump(bundle, out_dir / "pipeline.joblib")
    (out_dir / "meta.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    y0 = ROOT / "models" / "y0_saat_fold0.pt"
    if y0.exists():
        import shutil
        shutil.copy(y0, out_dir / "y0.pt")
