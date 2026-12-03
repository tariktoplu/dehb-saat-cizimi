"""Kırpılmış saat için ön işleme varyantları P0–P3 ve geçerlilik denetimi (spec Bölüm 4)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


@dataclass
class PreResult:
    image: np.ndarray | None
    valid: bool
    reason: str | None
    ink_ratio: float


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def illumination_correct(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Arka planı (çizgileri silen kapama + bulanıklık) kestirip böler; zemin ~255 olur."""
    k = max(3, int(round(gray.shape[0] * cfg["bg_kernel_frac"])) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k, k), 0).astype(np.float32)
    out = gray.astype(np.float32) / np.maximum(bg, 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(gray: np.ndarray, cfg: dict) -> np.ndarray:
    t = int(cfg["clahe_tile"])
    return cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(t, t)).apply(gray)


def sauvola_binary(gray: np.ndarray, cfg: dict) -> np.ndarray:
    th = threshold_sauvola(gray, window_size=int(cfg["sauvola_window"]) | 1, k=float(cfg["sauvola_k"]))
    return np.where(gray < th, 0, 255).astype(np.uint8)


def preprocess(crop_bgr: np.ndarray, variant: str, size: int, cfg: dict) -> PreResult:
    if min(crop_bgr.shape[:2]) < cfg["min_crop"]:
        return PreResult(None, False, "cok_kucuk", float("nan"))
    raw = _gray(crop_bgr)
    if raw.mean() < cfg["dark_mean"]:
        return PreResult(None, False, "cok_koyu", float("nan"))
    g = cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA)
    corr = illumination_correct(g, cfg)
    binary = sauvola_binary(corr, cfg)
    ink = float((binary == 0).mean())
    if ink < cfg["ink_min"]:
        return PreResult(None, False, "bos", ink)
    if ink > cfg["ink_max"]:
        return PreResult(None, False, "cok_koyu", ink)
    blur_min = float(cfg.get("blur_lap_min", 0.0))
    if blur_min > 0.0 and float(cv2.Laplacian(g, cv2.CV_64F).var()) < blur_min:
        return PreResult(None, False, "cok_bulanik", ink)
    if variant == "P0":
        img = g
    elif variant == "P1":
        img = clahe(corr, cfg)
    elif variant == "P2":
        img = binary
    elif variant == "P3":
        p1 = clahe(corr, cfg)
        img = np.dstack([corr, p1, cv2.Canny(p1, cfg["canny_low"], cfg["canny_high"])])
    elif variant == "P4":
        # Kenar koruyucu filtre + kağıt zemini beyazlatma (JPEG/kağıt kısayollarını temizler) + 3 kanal
        g_clean = cv2.bilateralFilter(g, 5, 25, 25)
        corr_c = illumination_correct(g_clean, cfg)
        bin_c = sauvola_binary(corr_c, cfg)
        near_ink = cv2.dilate((bin_c == 0).astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        clean_gray = np.where(near_ink > 0, clahe(corr_c, cfg), 255).astype(np.uint8)
        dist = cv2.distanceTransform((bin_c == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dist_u8 = np.clip(255.0 - (dist / max(float(dist.max()), 1.0)) * 255.0, 0, 255).astype(np.uint8)
        img = np.dstack([clean_gray, bin_c, dist_u8])
    else:
        raise ValueError(f"Bilinmeyen ön işleme varyantı: {variant}")
    return PreResult(np.ascontiguousarray(img), True, None, ink)
