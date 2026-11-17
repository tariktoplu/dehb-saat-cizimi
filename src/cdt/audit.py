"""Veri denetimi ve 'kör' (saat içeriğini görmeyen) genel görüntü istatistikleri."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cdt.data import load_image, resolve

STAT_KEYS = ["bright_mean", "bright_std", "r_mean", "g_mean", "b_mean", "sat_mean", "sharpness"]


def global_stats(img_bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = (img_bgr[:, :, i].astype(np.float64).mean() for i in range(3))
    return {
        "bright_mean": float(gray.mean()), "bright_std": float(gray.std()),
        "r_mean": float(r), "g_mean": float(g), "b_mean": float(b),
        "sat_mean": float(hsv[:, :, 1].mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def _small(img: np.ndarray, max_side: int = 1040) -> np.ndarray:
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def run_audit(manifest: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in manifest.itertuples():
        st = global_stats(_small(load_image(resolve(r.path))))
        hh, mm, ss = int(r.capture_time[:2]), int(r.capture_time[2:4]), int(r.capture_time[4:])
        rows.append({"image_id": r.image_id, **st, "file_kb": r.file_kb,
                     "session_code": int(r.session), "time_minutes": hh * 60 + mm + ss / 60})
    blind = pd.DataFrame(rows)
    blind.to_csv(out_dir / "blind_features.csv", index=False)
    m = manifest.merge(blind.drop(columns=["file_kb"]), on="image_id")
    report = {
        "n_images": int(len(manifest)),
        "class_counts": manifest["label_name"].value_counts().to_dict(),
        "sizes": manifest.groupby(["width", "height"]).size().rename("n").reset_index().to_dict("records"),
        "class_by_session": pd.crosstab(manifest["label_name"], manifest["session"]).to_dict(),
        "stats_by_class": m.groupby("label_name")[STAT_KEYS + ["file_kb"]].agg(["mean", "std"]).round(2)
                           .to_dict(),
    }
    report["stats_by_class"] = {f"{k[0]}_{k[1]}": v for k, v in report["stats_by_class"].items()}
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    return report
