"""Saat bölgesi: kör dışa aktarım, YOLO txt okuma, kırpma, klasik bulucu (R1), IoU."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cdt.data import load_image, resolve

Box = tuple[float, float, float, float]  # (xc, yc, w, h), 0–1 normalize


def export_blind(manifest: pd.DataFrame, out_dir: Path, map_path: Path, seed: int = 42,
                 max_side: int = 1600) -> pd.DataFrame:
    """Görüntüleri karıştırılmış sırayla 0001.jpg… olarak yazar (EXIF'siz, yönlendirilmiş piksel)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(seed).permutation(len(manifest))
    rows = []
    for k, i in enumerate(order, start=1):
        r = manifest.iloc[int(i)]
        img = load_image(resolve(r["path"]))
        s = max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        bid = f"{k:04d}"
        cv2.imwrite(str(out_dir / f"{bid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"blind_id": bid, "image_id": r["image_id"]})
    bm = pd.DataFrame(rows)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    bm.to_csv(map_path, index=False)
    return bm


def read_yolo_boxes(txt: Path) -> list[tuple[int, Box]]:
    out = []
    for line in Path(txt).read_text().split("\n"):
        parts = line.split()
        if len(parts) == 5:
            out.append((int(parts[0]), tuple(float(v) for v in parts[1:])))
    return out


def write_yolo_box(txt: Path, box: Box, cls: int = 0) -> None:
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text(f"{cls} " + " ".join(f"{v:.6f}" for v in box) + "\n")


def load_roi_table(labels_dir: Path, blind_map: pd.DataFrame) -> pd.DataFrame:
    rows, bad = [], []
    for r in blind_map.itertuples():
        bid = f"{int(r.blind_id):04d}" if str(r.blind_id).isdigit() else str(r.blind_id)
        p = Path(labels_dir) / f"{bid}.txt"
        boxes = read_yolo_boxes(p) if p.exists() else []
        if len(boxes) != 1:
            bad.append(f"{bid}({len(boxes)} kutu)")
            continue
        rows.append({"image_id": r.image_id, **dict(zip(["xc", "yc", "w", "h"], boxes[0][1]))})
    if bad:
        raise ValueError("Her görüntüde tam bir saat kutusu olmalı; sorunlu: " + ", ".join(bad))
    return pd.DataFrame(rows, columns=["image_id", "xc", "yc", "w", "h"])


def box_to_pixels(box: Box, w: int, h: int) -> tuple[int, int, int, int]:
    xc, yc, bw, bh = box
    return (int(round((xc - bw / 2) * w)), int(round((yc - bh / 2) * h)),
            int(round((xc + bw / 2) * w)), int(round((yc + bh / 2) * h)))


def crop_clock(img: np.ndarray, box: Box, margin: float = 0.10, pad_value: int = 255) -> np.ndarray:
    """Kutu merkezli, kenar = max(w,h)·(1+2·margin) kare kırpma; taşan kısım pad_value ile doldurulur."""
    H, W = img.shape[:2]
    xc, yc, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    side = int(round(max(bw, bh) * (1 + 2 * margin)))
    x0, y0 = int(round(xc - side / 2)), int(round(yc - side / 2))
    shape = (side, side) + img.shape[2:]
    out = np.full(shape, pad_value, img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def ink_mask(gray: np.ndarray, cfg: dict) -> np.ndarray:
    block = int(cfg.get("adaptive_block", 51)) | 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                 block, int(cfg.get("adaptive_c", 15)))


def detect_clock_classic(img_bgr: np.ndarray, cfg: dict) -> Box | None:
    """R1: mürekkep maskesi → morfolojik kapama → bağlı bileşenler; yoğunluk ve en-boy kuralı (Hu 2026).
    Aday yoksa Hough daire denenir. Hiçbiri yoksa None."""
    H0, W0 = img_bgr.shape[:2]
    s = cfg.get("work_side", 1000) / max(H0, W0)
    img = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = ink_mask(gray, cfg)
    k = max(3, int(min(H, W) * cfg["close_frac"]))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    best, best_area = None, 0
    min_side = cfg["min_side_frac"] * min(H, W)
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if min(w, h) < min_side or max(w / W, h / H) > cfg.get("max_side_frac", 1.0):
            continue
        aspect = w / h
        if not (cfg["aspect_min"] <= aspect <= cfg["aspect_max"]):
            continue
        density = float((ink[y:y + h, x:x + w] > 0).mean())
        if density >= cfg["density_max"] or density < cfg.get("density_min", 0.005):
            continue
        if w * h > best_area:
            best, best_area = (x, y, w, h), w * h
    if best is None and cfg.get("hough_fallback", True):
        g = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=min(H, W) / 4, param1=120,
                                   param2=cfg.get("hough_param2", 60), minRadius=int(min_side / 2),
                                   maxRadius=int(min(H, W) / 2))
        if circles is not None:
            cx, cy, r = max(circles[0], key=lambda c: c[2])
            best = (cx - r, cy - r, 2 * r, 2 * r)
    if best is None:
        return None
    x, y, w, h = best
    return ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H)
