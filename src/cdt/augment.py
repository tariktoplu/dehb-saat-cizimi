"""Veri artırma setleri A0–A3, TTA ve artırılmış öznitelik satırları (spec Bölüm 5).

Çevirme, 90/180° döndürme, mixup, GAN yoktur. Geometrik dönüşümler çizimi çerçeve dışına
taşırsa parametreler yeniden örneklenir (spec aralıkları korunur).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from cdt.config import load_yaml

WHITE = 255


def _cfg() -> dict:
    return load_yaml("configs/augment.yaml")


def _ink_mask(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return g < 128


def _affine(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    h, w = img.shape[:2]
    ink = _ink_mask(img)
    ys, xs = np.nonzero(ink)
    pts = np.stack([xs, ys], 1).astype(np.float32) if len(xs) else None
    for _ in range(20):
        ang = rng.uniform(-c["rotate"], c["rotate"])
        sc = rng.uniform(*c["scale"])
        sh = np.tan(np.radians(rng.uniform(-c["shear"], c["shear"])))
        tx, ty = rng.uniform(-c["shift"], c["shift"], 2) * (w, h)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M = np.vstack([M, [0, 0, 1]]) @ np.array([[1, sh, -sh * h / 2], [0, 1, 0], [0, 0, 1]])
        M = M[:2]
        M[:, 2] += (tx, ty)
        if pts is None:
            break
        q = pts @ M[:, :2].T + M[:, 2]
        if q[:, 0].min() >= 1 and q[:, 1].min() >= 1 and q[:, 0].max() < w - 1 and q[:, 1].max() < h - 1:
            break
    else:
        return img.copy()
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(WHITE,) * 3)


def _photometric(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    out = img.astype(np.float32)
    a = 1 + rng.uniform(-c["contrast"], c["contrast"])
    b = rng.uniform(-c["brightness"], c["brightness"]) * 255
    out = (out - 128) * a + 128 + b
    if rng.random() < c["p_blur"]:
        s = rng.uniform(0.1, c["blur_sigma_max"])
        out = cv2.GaussianBlur(out, (0, 0), s)
    if rng.random() < c["p_noise"]:
        out = out + rng.normal(0, rng.uniform(0, c["noise_sigma_max"]), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < c["p_perspective"]:
        h, w = out.shape[:2]
        d = c["perspective"] * min(h, w)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32)
        out = cv2.warpPerspective(out, cv2.getPerspectiveTransform(src, dst), (w, h),
                                  borderValue=(WHITE,) * 3)
    return out


def _stroke(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    k = int(rng.integers(1, c["stroke_px_max"] + 1))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    if rng.random() < 0.5:
        return cv2.erode(img, ker)  # koyu çizgi kalınlaşır
    return cv2.dilate(img, ker)  # koyu çizgi incelir


def _elastic(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), c["elastic_sigma"]) * c["elastic_alpha"]
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), c["elastic_sigma"]) * c["elastic_alpha"]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=(WHITE,) * 3)


def get_augmenter(name: str, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    if name == "A0":
        return lambda img: img
    c = _cfg()
    rng = np.random.default_rng(seed)

    def aug(img: np.ndarray) -> np.ndarray:
        out = _affine(img, rng, c)
        if name in ("A2", "A3"):
            out = _photometric(out, rng, c)
        if name == "A3":
            if rng.random() < c["p_stroke"]:
                out = _stroke(out, rng, c)
            if rng.random() < c["p_elastic"]:
                out = _elastic(out, rng, c)
        return out
    if name not in ("A1", "A2", "A3"):
        raise ValueError(f"Bilinmeyen artırma seti: {name}")
    return aug


def augment_n(img: np.ndarray, name: str, n: int, seed: int) -> list[np.ndarray]:
    aug = get_augmenter(name, seed)
    return [aug(img) for _ in range(n)]


def tta_views(img: np.ndarray, angles=(-2, -1, 0, 1, 2)) -> list[np.ndarray]:
    h, w = img.shape[:2]
    out = []
    for a in angles:
        if a == 0:
            out.append(img)
            continue
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        out.append(cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(WHITE,) * 3))
    return out


def copies_per_class(label: int) -> int:
    c = _cfg()["copies"]
    return int(c["dehb"] if label == 1 else c["saglam"])


def _image_seed(image_id: str, name: str) -> int:
    return int(hashlib.sha256(f"{image_id}|{name}".encode()).hexdigest()[:8], 16)


def augmented_feature_rows(train: pd.DataFrame, name: str, roi: str, seed: int,
                           crop_loader: Callable[[str], np.ndarray] | None = None,
                           feat_fn: Callable[[np.ndarray], dict] | None = None,
                           cache: Path | None | str = "default") -> tuple[pd.DataFrame, np.ndarray]:
    """Eğitim görüntülerinin artırılmış kopyalarının öznitelikleri. Kopyalar görüntü kimliğine bağlı
    tohumla üretilir (fold'dan bağımsız), böylece önbelleklenebilir; yalnızca train içindeki
    kimlikler kullanılır."""
    from cdt.config import ROOT
    if crop_loader is None or feat_fn is None:
        from cdt.features_handcrafted import compute_image_features
        from cdt.predict_utils import load_crop
        pcfg = load_yaml("configs/preprocess.yaml")
        crop_loader = crop_loader or (lambda iid: load_crop(iid, roi))
        feat_fn = feat_fn or (lambda crop: compute_image_features(crop, pcfg["sizes"]["handcrafted"], pcfg) or {})
    if cache == "default":
        cache = ROOT / "runs" / "cache" / f"aug_{name}_{roi}.parquet"
    store = pd.read_parquet(cache) if cache is not None and Path(cache).exists() else pd.DataFrame()
    rows, ys, new = [], [], {}
    for r in train.itertuples():
        n = copies_per_class(int(r.label))
        keys = [f"{r.image_id}#{k}" for k in range(n)]
        missing = [k for k in keys if k not in store.index]
        if missing:
            crops = augment_n(crop_loader(r.image_id), name, n, _image_seed(r.image_id, name))
            for k, crop in zip(keys, crops):
                if k in missing:
                    new[k] = feat_fn(crop)
        rows += keys
        ys += [int(r.label)] * n
    if new:
        store = pd.concat([store, pd.DataFrame.from_dict(new, orient="index")])
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            store.to_parquet(cache)
    return store.loc[rows], np.array(ys)
