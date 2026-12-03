"""E4 vs E5 kamera pertürbasyon dayanıklılığı, tek-oturum OOF ve R1 uçtan uca stres denetimi.

Ham görüntüleri görsel olarak açmadan yalnızca sayısal tahmin ve istatistik üretir.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import yaml

from cdt.cli import roi_boxes
from cdt.config import ROOT
from cdt.data import load_image, load_manifest, resolve
from cdt.predict import analyze, export_final_model


def _perturbations(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    m_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 8.0, 1.0)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 25])
    if not ok:
        raise RuntimeError("JPEG encode başarısız")
    jpeg_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return {
        "dark_0.55x": np.clip(img.astype(np.float32) * 0.55, 0, 255).astype(np.uint8),
        "bright_1.35x": np.clip(img.astype(np.float32) * 1.35, 0, 255).astype(np.uint8),
        "blur_s2": cv2.GaussianBlur(img, (0, 0), 2.0),
        "rot_8deg": cv2.warpAffine(img, m_rot, (w, h), borderValue=(255, 255, 255)),
        "jpeg_q25": jpeg_img,
    }


def _eval_perturbations(model_dir: Path, subset: pd.DataFrame, boxes: dict) -> dict[str, dict]:
    clean = {}
    for r in subset.itertuples():
        img = load_image(resolve(r.path))
        box = boxes[r.image_id]
        res = analyze(img, model_dir, detector_mode="classic", user_box=box)
        clean[r.image_id] = (res.status, res.prob)

    pert_names = ["dark_0.55x", "bright_1.35x", "blur_s2", "rot_8deg", "jpeg_q25"]
    agg = {p: {"deltas": [], "flips": 0, "unavail": 0} for p in pert_names}
    for r in subset.itertuples():
        img = load_image(resolve(r.path))
        box = boxes[r.image_id]
        c_status, c_prob = clean[r.image_id]
        for pname, pimg in _perturbations(img).items():
            res = analyze(pimg, model_dir, detector_mode="classic", user_box=box)
            if res.status != "ok" or c_status != "ok" or res.prob is None or c_prob is None:
                agg[pname]["unavail"] += 1
                continue
            agg[pname]["deltas"].append(abs(float(res.prob) - float(c_prob)))
            if (float(c_prob) >= 0.5) != (float(res.prob) >= 0.5):
                agg[pname]["flips"] += 1

    out = {}
    for pname in pert_names:
        ds = agg[pname]["deltas"]
        out[pname] = {
            "mean_abs_delta": float(np.mean(ds)) if ds else float("nan"),
            "max_abs_delta": float(np.max(ds)) if ds else float("nan"),
            "flips": int(agg[pname]["flips"]),
            "unavail": int(agg[pname]["unavail"]),
        }
    return out


def _single_session_oof(manifest: pd.DataFrame, exp_ids: list[str], session: str = "20220103") -> list[dict]:
    sess_ids = set(manifest.loc[manifest["session"].astype(str) == session, "image_id"])
    rows = []
    for eid in exp_ids:
        cands = sorted((ROOT / "runs").glob(f"*_{eid}_splits_v1"))
        if not cands:
            continue
        pfile = cands[-1] / "predictions.csv"
        if not pfile.exists():
            continue
        df = pd.read_csv(pfile)
        sub = df[df["image_id"].isin(sess_ids)]
        aucs = []
        for _, grp in sub.groupby("repeat"):
            if grp["y_true"].nunique() == 2:
                aucs.append(float(roc_auc_score(grp["y_true"], grp["y_prob"])))
        rows.append({
            "exp_id": eid,
            "run": cands[-1].name,
            "n_repeats": len(aucs),
            "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        })
    return rows


def main() -> None:
    manifest = load_manifest(verify=False)
    boxes = roi_boxes("R0")
    pos = manifest[manifest["label"] == 1].sort_values("image_id").head(5)
    neg = manifest[manifest["label"] == 0].sort_values("image_id").head(5)
    subset = pd.concat([pos, neg], ignore_index=True)

    final_dir = ROOT / "models" / "final"
    final_meta = yaml.safe_load((final_dir / "meta.yaml").read_text(encoding="utf-8"))
    final_id = final_meta.get("exp_id", "?")

    with tempfile.TemporaryDirectory() as tmp:
        e4_dir = Path(tmp) / "E4"
        export_final_model("E4", e4_dir)
        pert_e4 = _eval_perturbations(e4_dir, subset, boxes)

    pert_e5 = _eval_perturbations(final_dir, subset, boxes)

    # Uçtan uca (user_box=None, detector=classic) 49 görüntü testi
    ok_count = 0
    reasons: dict[str, int] = {}
    for r in manifest.itertuples():
        img = load_image(resolve(r.path))
        res = analyze(img, final_dir, detector_mode="classic", user_box=None)
        if res.status == "ok":
            ok_count += 1
        else:
            key = res.reason or "bilinmeyen"
            reasons[key] = reasons.get(key, 0) + 1

    # Geçersiz girdi / bulanıklık reddi doğrulamaları
    sample_r = subset.iloc[0]
    sample_img = load_image(resolve(sample_r.path))
    sample_box = boxes[sample_r.image_id]
    res_blur = analyze(cv2.GaussianBlur(sample_img, (0, 0), 18.0), final_dir,
                       detector_mode="classic", user_box=sample_box)
    res_blank = analyze(np.full((1200, 1000, 3), 255, np.uint8), final_dir,
                        detector_mode="classic", user_box=None)
    res_dark = analyze(np.full((1200, 1000, 3), 10, np.uint8), final_dir,
                       detector_mode="classic", user_box=None)

    sess_rows = _single_session_oof(
        manifest,
        ["K1", "H1", "H9", "H13", "F1", "F17", "F24", "F25", "F26", "E4", "E5"],
        session="20220103",
    )

    roi_eval_dirs = sorted((ROOT / "runs").glob("*_roi_R1"))
    roi_eval = json.loads((roi_eval_dirs[-1] / "roi_eval.json").read_text()) if roi_eval_dirs else {}

    summary = pd.read_csv(ROOT / "runs" / "summary.csv")
    r1_rows = []
    for eid in ["H1", "F1", "H13", "F25", "F26"]:
        m = summary[(summary["exp_id"] == eid) & (summary["run"].str.contains("@roi=R1", regex=False))]
        if not m.empty:
            r1_rows.append(m.sort_values("run").iloc[-1].to_dict())

    lines = [
        "# Stres, Kamera Dayanıklılığı ve Sızıntı Denetimi Raporu",
        "",
        f"> [!NOTE]\n> Bu sistem tanı koymaz; uzman (çocuk psikiyatrisi / nöropsikoloji) değerlendirmesini destekleyen karar destek aracıdır. Aktif `models/final` paketi: **{final_id}**.",
        "",
        "## 1. Kamera Pertürbasyon Dayanıklılığı (`E4` vs `E5`, 10 dengeli görüntü, `R0` kutusu)",
        "",
        "| Pertürbasyon | `E4` ort. \\|Δp\\| | `E4` maks. \\|Δp\\| | `E4` etiket dönmesi | `E5` ort. \\|Δp\\| | `E5` maks. \\|Δp\\| | `E5` etiket dönmesi |",
        "|---|---|---|---|---|---|---|",
    ]
    for pname in ["dark_0.55x", "bright_1.35x", "blur_s2", "rot_8deg", "jpeg_q25"]:
        a, b = pert_e4[pname], pert_e5[pname]
        lines.append(
            f"| `{pname}` | {a['mean_abs_delta']:.3f} | {a['max_abs_delta']:.3f} | {a['flips']}/10 "
            f"| {b['mean_abs_delta']:.3f} | {b['max_abs_delta']:.3f} | {b['flips']}/10 |"
        )

    lines += [
        "",
        "## 2. Uçtan Uca Tam Sayfa ve Kalite Reddi Doğrulaması (`models/final`, `detector=classic`)",
        "",
        f"- 49 tam sayfa fotoğrafta (`user_box=None`): **{ok_count}/49** `status == \"ok\"`"
        + (f" (redler: {reasons})" if reasons else ""),
        f"- Aşırı bulanık girdi (`GaussianBlur sigma=18`): `status={res_blur.status}`, `reason={res_blur.reason}`",
        f"- Boş beyaz sayfa (`255`): `status={res_blank.status}`, `reason={res_blank.reason}`",
        f"- Çok karanlık sayfa (`10`): `status={res_dark.status}`, `reason={res_dark.reason}`",
        "",
        "## 3. Tek-Oturum (`20220103`: 39 DEHB + 5 sağlam) OOF ROC-AUC Duyarlılık Analizi",
        "",
        "| Kol | Koşu | Tekrar | Tek-oturum OOF AUC (ort ± SS) |",
        "|---|---|---|---|",
    ]
    for sr in sess_rows:
        lines.append(f"| `{sr['exp_id']}` | `{sr['run']}` | {sr['n_repeats']} | {sr['auc_mean']:.3f} ± {sr['auc_sd']:.3f} |")

    lines += [
        "",
        "## 4. Otomatik Saat Bulucu (`R1`) ve Uçtan Uca `@roi=R1` Sonuçları",
        "",
    ]
    if roi_eval:
        lines.append(
            f"- `R1` kutu değerlendirmesi (`{roi_eval_dirs[-1].name}`): bulunan **{roi_eval['found']}/{roi_eval['n']}**, "
            f"ortalama IoU **{roi_eval['iou_mean']:.3f}**, IoU≥0.70 başarı oranı **%{100 * roi_eval['success_rate']:.1f}**."
        )
    lines += [
        "",
        "| Kol (`@roi=R1`) | AUC (ort ± SS) | Dengeli Doğruluk | MCC | Duyarlılık | Özgüllük |",
        "|---|---|---|---|---|---|",
    ]
    for rr in r1_rows:
        lines.append(
            f"| `{rr['exp_id']}@roi=R1` | {rr['auc']:.3f} ± {rr['auc_sd']:.3f} | {rr['bal_acc']:.3f} "
            f"| {rr['mcc']:.3f} | {rr['sensitivity']:.3f} | {rr['specificity']:.3f} |"
        )

    out_path = ROOT / "docs" / "raporlar" / "stres_ve_sizinti_denetimi.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()
