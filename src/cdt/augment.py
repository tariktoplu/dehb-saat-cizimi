"""Veri artırma setleri A0–A5, TTA ve artırılmış öznitelik satırları (spec Bölüm 5).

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


def _border_val(img: np.ndarray):
    return WHITE if img.ndim == 2 else (WHITE, WHITE, WHITE)


def _affine(img: np.ndarray, rng: np.random.Generator, c: dict, scale_down: float = 1.0) -> np.ndarray:
    h, w = img.shape[:2]
    ink = _ink_mask(img)
    ys, xs = np.nonzero(ink)
    pts = np.stack([xs, ys], 1).astype(np.float32) if len(xs) else None
    rot = c["rotate"] * scale_down
    sh_max = c["shear"] * scale_down
    shift = c["shift"] * scale_down
    s_lo, s_hi = c["scale"]
    s_lo = 1.0 - (1.0 - s_lo) * scale_down
    s_hi = 1.0 + (s_hi - 1.0) * scale_down
    for _ in range(20):
        ang = rng.uniform(-rot, rot)
        sc = rng.uniform(s_lo, s_hi)
        sh = np.tan(np.radians(rng.uniform(-sh_max, sh_max)))
        tx, ty = rng.uniform(-shift, shift, 2) * (w, h)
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
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=_border_val(img))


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
                                  borderValue=_border_val(out))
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
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=_border_val(img))


def _grid_distort(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    """5×5 kontrol noktalarıyla yerel çizim bükülmesi (çerçeve sınırları sabit)."""
    h, w = img.shape[:2]
    steps = int(c.get("grid_steps", 5))
    lim = float(c.get("grid_distort", 0.12))
    xs = np.linspace(0, w - 1, steps + 1, dtype=np.float32)
    ys = np.linspace(0, h - 1, steps + 1, dtype=np.float32)
    dx_grid = np.zeros((steps + 1, steps + 1), dtype=np.float32)
    dy_grid = np.zeros((steps + 1, steps + 1), dtype=np.float32)
    dx_grid[1:-1, 1:-1] = rng.uniform(-lim, lim, (steps - 1, steps - 1)) * (w / steps)
    dy_grid[1:-1, 1:-1] = rng.uniform(-lim, lim, (steps - 1, steps - 1)) * (h / steps)
    map_x = cv2.resize(np.meshgrid(xs, ys)[0] + dx_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    map_y = cv2.resize(np.meshgrid(xs, ys)[1] + dy_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderValue=_border_val(img))


def _shadow_gradient(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    """2B doğrusal aydınlatma/gölge gradyanı (Bako 2017 ilhamlı; oturum parlaklık kısayolunu kırar)."""
    h, w = img.shape[:2]
    lo, hi = c.get("shadow_strength", [0.15, 0.35])
    strength = float(rng.uniform(lo, hi))
    theta = float(rng.uniform(0, 2 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / max(w - 1, 1)) - 0.5
    yy = (yy / max(h - 1, 1)) - 0.5
    proj = xx * np.cos(theta) + yy * np.sin(theta) + 0.5
    grad = np.clip(1.0 - strength * np.clip(proj, 0.0, 1.0), 0.60, 1.05)
    if img.ndim == 3:
        grad = grad[:, :, None]
    return np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)


def _gamma(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    lo, hi = c.get("gamma_range", [0.75, 1.30])
    g = float(rng.uniform(lo, hi))
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** g) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def _jpeg_compress(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    """WhatsApp / mobil JPEG sıkıştırma blok izlerini simüle eder."""
    q_lo, q_hi = c.get("jpeg_quality", [25, 75])
    q = int(rng.integers(int(q_lo), int(q_hi) + 1))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return img
    flag = cv2.IMREAD_GRAYSCALE if img.ndim == 2 else cv2.IMREAD_COLOR
    dec = cv2.imdecode(buf, flag)
    return dec if dec is not None else img


def _camera_blur(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    """Odak dışı Gauss bulanıklığı veya yönsel el titremesi (motion blur)."""
    if rng.random() < 0.5:
        s_lo, s_hi = c.get("defocus_sigma", [0.6, 2.2])
        return cv2.GaussianBlur(img, (0, 0), float(rng.uniform(s_lo, s_hi)))
    k_lo, k_hi = c.get("motion_kernel", [3, 7])
    k = int(rng.integers(int(k_lo), int(k_hi) + 1)) | 1
    ker = np.zeros((k, k), dtype=np.float32)
    ker[k // 2, :] = 1.0 / k
    ang = float(rng.uniform(0, 180))
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), ang, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    s = float(ker.sum())
    if s > 0:
        ker /= s
    pad = k // 2
    bval = WHITE if img.ndim == 2 else (WHITE, WHITE, WHITE)
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bval)
    filtered = cv2.filter2D(padded, -1, ker)
    return filtered[pad:pad + img.shape[0], pad:pad + img.shape[1]]


def _micro_cutout(img: np.ndarray, rng: np.random.Generator, c: dict) -> np.ndarray:
    """Silik kalem / kesintili çizgi simülasyonu; toplam mürekkebin >%60'ını korur."""
    out = img.copy()
    h, w = out.shape[:2]
    base_ink = _ink_mask(out).sum()
    if base_ink < 30:
        return out
    max_sz = max(3, int(min(h, w) * float(c.get("cutout_max_frac", 0.06))))
    holes = int(rng.integers(1, int(c.get("cutout_holes", 2)) + 1))
    fill = _border_val(out)
    for _ in range(holes):
        rw = int(rng.integers(2, max_sz + 1))
        rh = int(rng.integers(2, max_sz + 1))
        x0 = int(rng.integers(0, max(1, w - rw)))
        y0 = int(rng.integers(0, max(1, h - rh)))
        cand = out.copy()
        cand[y0:y0 + rh, x0:x0 + rw] = fill
        if _ink_mask(cand).sum() >= 0.60 * base_ink:
            out = cand
    return out


def get_augmenter(name: str, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    base = name.removesuffix("_heavy")
    if base == "A0":
        return lambda img: img
    if base not in ("A1", "A2", "A3", "A4", "A5", "A6"):
        raise ValueError(f"Bilinmeyen artırma seti: {name}")
    c = _cfg()
    rng = np.random.default_rng(seed)

    def aug(img: np.ndarray) -> np.ndarray:
        if base in ("A5", "A6"):
            out = _affine(img, rng, c, scale_down=0.75 if base == "A6" else 0.82)
            pool = [
                lambda im: _elastic(im, rng, c),
                lambda im: _grid_distort(im, rng, c),
                lambda im: _stroke(im, rng, c),
                lambda im: _shadow_gradient(im, rng, c),
                lambda im: _gamma(im, rng, c),
                lambda im: _photometric(im, rng, c),
                lambda im: _micro_cutout(im, rng, c),
            ]
            k = int(rng.choice([1, 2]))
            for idx in rng.choice(len(pool), size=k, replace=False):
                out = pool[int(idx)](out)
            if base == "A6":
                if rng.random() < 0.65:
                    out = _camera_blur(out, rng, c)
                if rng.random() < 0.70:
                    out = _jpeg_compress(out, rng, c)
            return out

        out = _affine(img, rng, c)
        if base in ("A2", "A3", "A4"):
            out = _photometric(out, rng, c)
        if base == "A3":
            if rng.random() < c["p_stroke"]:
                out = _stroke(out, rng, c)
            if rng.random() < c["p_elastic"]:
                out = _elastic(out, rng, c)
        elif base == "A4":
            if rng.random() < c.get("p_shadow", 0.5):
                out = _shadow_gradient(out, rng, c)
            if rng.random() < c.get("p_gamma", 0.5):
                out = _gamma(out, rng, c)
            if rng.random() < c.get("p_grid", 0.5):
                out = _grid_distort(out, rng, c)
            if rng.random() < c["p_stroke"]:
                out = _stroke(out, rng, c)
            if rng.random() < c.get("p_cutout", 0.4):
                out = _micro_cutout(out, rng, c)
        return out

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
        out.append(cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=_border_val(img)))
    return out


def copies_per_class(label: int, heavy: bool = False) -> int:
    c = _cfg()["copies_heavy" if heavy else "copies"]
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
        cache = ROOT / "runs" / "cache" / f"aug_v2_{name}_{roi}.parquet"
    store = pd.read_parquet(cache) if cache is not None and Path(cache).exists() else pd.DataFrame()
    heavy = name.endswith("_heavy")
    rows, ys, new = [], [], {}
    for r in train.itertuples():
        n = copies_per_class(int(r.label), heavy=heavy)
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
