"""Tek fotoğraf analizi (arayüz için). Sistem tanı koymaz; uzman değerlendirmesini destekler."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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


def band_for(p: float) -> str:
    return "dusuk" if p < 0.4 else ("yuksek" if p > 0.6 else "belirsiz")


def _detect_yolo(img: np.ndarray, weights: Path):
    from cdt.yolo_arms import detect_clock_yolo
    return detect_clock_yolo(img, weights)


def _fail(reason: str, **k) -> AnalysisResult:
    return AnalysisResult("analiz_edilemedi", reason, None, None, **k)


def analyze(image_path: Path, model_dir: Path) -> AnalysisResult:
    from cdt.features_handcrafted import compute_image_features
    from cdt.preprocess import preprocess
    model_dir = Path(model_dir)
    meta = yaml.safe_load((model_dir / "meta.yaml").read_text())
    pcfg, rcfg = load_yaml("configs/preprocess.yaml"), load_yaml("configs/roi.yaml")
    img = load_image(image_path)
    gray_mean = float(img.mean())
    if gray_mean < pcfg["dark_mean"]:
        return _fail("cok_koyu")
    box = None
    if (model_dir / "y0.pt").exists():
        box = _detect_yolo(img, model_dir / "y0.pt")
    if box is None:
        box = detect_clock_classic(img, rcfg)
    if box is None:
        return _fail("saat_bulunamadi")
    crop = crop_clock(img, box, rcfg["crop_margin"])
    chk = preprocess(crop, "P1", pcfg["sizes"]["cnn"], pcfg)
    if not chk.valid:
        return _fail(chk.reason, crop=crop, box=box)
    feats = compute_image_features(crop, pcfg["sizes"]["handcrafted"], pcfg) or {}
    # Güvenlik: joblib (pickle) yalnızca bu projenin export_final_model ile ürettiği yerel model
    # klasöründen yüklenir; dışarıdan gelen dosya yüklenmemelidir.
    bundle = joblib.load(model_dir / "pipeline.joblib")
    if meta["kol"] == "H":
        X = pd.DataFrame([feats]).reindex(columns=bundle["columns"])
    elif meta["kol"] == "F":
        from cdt.features_deep import BACKBONES, embed
        bb = meta["ozellik"].split("+")[0]
        pre = preprocess(crop, meta["preprocess"], pcfg["sizes"]["cnn"], pcfg).image
        X = pd.DataFrame(embed([pre], bb), columns=[f"emb_{i}" for i in range(BACKBONES[bb])])
        X = X.reindex(columns=bundle["columns"])
    else:
        raise ValueError(f"Arayüz için desteklenmeyen kol: {meta['kol']}")
    p = float(bundle["pipeline"].predict_proba(X)[:, 1][0])
    display = {k: v for k, v in feats.items() if k.startswith("geo_")}
    return AnalysisResult("ok", None, p, band_for(p), display, crop, None, box)


def export_final_model(exp_id: str, out_dir: Path) -> None:
    """Kazanan H/F hattını 49 görüntünün tamamıyla, iç CV'de seçilen ayarlarla yeniden eğitip kaydeder."""
    from cdt.config import get_experiment
    from cdt.data import load_manifest
    from cdt.models_classic import _grid, fit_predict_nested, make_pipeline
    exp = get_experiment(exp_id)
    m = load_manifest(verify=False)
    ids, y = list(m.image_id), m.label.to_numpy()
    if exp.kol == "H":
        from cdt.features_handcrafted import feature_table
        X = feature_table(ids, tuple(exp.ozellik.split("+")), roi=exp.roi)
    elif exp.kol == "F":
        from cdt.features_deep import embedding_table
        X = embedding_table(ids, exp.ozellik.split("+")[0], exp.preprocess, 224, exp.roi)
    else:
        raise ValueError("Arayüz dışa aktarımı yalnızca H ve F kolları için")
    ok = ~X.isna().all(axis=1)
    _, best = fit_predict_nested(X[ok], y[ok.to_numpy()], X[ok].iloc[:1], exp.model, _grid(exp.model))
    pipe = make_pipeline(exp.model).set_params(**best).fit(X[ok], y[ok.to_numpy()])
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "columns": list(X.columns), "best_params": best}, out_dir / "pipeline.joblib")
    (out_dir / "meta.yaml").write_text(yaml.safe_dump({"exp_id": exp.id, "kol": exp.kol, "preprocess": exp.preprocess,
                                                       "ozellik": exp.ozellik, "roi_train": exp.roi}))
    y0 = ROOT / "models" / "y0_saat_fold0.pt"
    if y0.exists():
        import shutil
        shutil.copy(y0, out_dir / "y0.pt")
