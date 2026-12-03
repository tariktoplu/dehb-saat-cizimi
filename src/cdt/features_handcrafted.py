"""El yapımı öznitelikler: saate özgü geometri (geo) ve doku (tex). Spec Bölüm 6-H.

geo: P2 ikili görüntü (mürekkep 0, zemin 255). tex: P1 gri görüntü.
Eksik bileşen hata vermez, NaN verir.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor
from skimage.morphology import skeletonize

NAN = float("nan")
GEO_KEYS = ["ink_ratio", "outer_circularity", "outer_ellipse_ratio", "center_offset",
            "quad_q1", "quad_q2", "quad_q3", "quad_q4", "quad_imbalance", "n_components",
            "max_angular_gap", "comp_radius_mean", "comp_radius_std", "n_hand_lines",
            "hand_angle_diff", "hand_length_ratio", "stroke_mean", "stroke_std",
            "skel_endpoints", "skel_branchpoints", "sym_lr", "sym_ud",
            "contour_closure", "digit_angle_cv", "ul_quad_ratio",
            "ring_center_ratio", "ring_mid_ratio", "ring_outer_ratio",
            "hand_center_dist", "comp_area_cv"]


def _flip_sym(ink: np.ndarray, cx: float, cy: float, axis: str) -> float:
    h, w = ink.shape
    M = np.float32([[-1, 0, 2 * cx], [0, 1, 0]]) if axis == "lr" else np.float32([[1, 0, 0], [0, -1, 2 * cy]])
    f = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
    a, b = ink > 0, f > 0
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else NAN


def geo_features(binary: np.ndarray) -> dict[str, float]:
    ink = (binary == 0).astype(np.uint8)
    H, W = ink.shape
    f = {k: NAN for k in GEO_KEYS}
    f["ink_ratio"] = float(ink.mean())
    if ink.sum() < 20:
        f.update(n_components=0.0, n_hand_lines=0.0)
        return f
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cnts, key=cv2.contourArea)
    area, per = cv2.contourArea(outer), cv2.arcLength(outer, True)

    ys, xs = np.nonzero(ink)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    hull_area, hull_per = float(cv2.contourArea(hull)), float(cv2.arcLength(hull, True))
    is_closed = hull_area > 0 and area >= 0.25 * hull_area
    f["contour_closure"] = float(min(1.0, area / max(hull_area, 1.0)))
    ref_contour = outer if is_closed else hull
    ref_area = area if is_closed else hull_area
    ref_per = per if is_closed else hull_per

    if is_closed and per > 0:
        f["outer_circularity"] = float(4 * math.pi * area / per ** 2)
    elif hull_per > 0:
        f["outer_circularity"] = float((4 * math.pi * hull_area / hull_per ** 2) * f["contour_closure"])

    if len(ref_contour) >= 5:
        (ex, ey), (ma, mb), _ = cv2.fitEllipse(ref_contour)
        f["outer_ellipse_ratio"] = float(min(ma, mb) / max(ma, mb)) if max(ma, mb) > 0 else NAN
    mo = cv2.moments(ref_contour)
    if mo["m00"] <= 0:
        return f
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    R = math.sqrt(ref_area / math.pi) if ref_area > 0 else max(H, W) / 2
    f["center_offset"] = float(math.hypot(xs.mean() - cx, ys.mean() - cy) / R)
    q = np.array([((xs >= cx) & (ys < cy)).sum(), ((xs < cx) & (ys < cy)).sum(),
                  ((xs < cx) & (ys >= cy)).sum(), ((xs >= cx) & (ys >= cy)).sum()], float)
    q /= q.sum()
    f.update(quad_q1=q[0], quad_q2=q[1], quad_q3=q[2], quad_q4=q[3], quad_imbalance=float(q.max() - q.min()))
    f["ul_quad_ratio"] = float(q[1] / max(q[0], 1e-4))

    dists_norm = np.hypot(xs - cx, ys - cy) / max(R, 1e-6)
    f["ring_center_ratio"] = float((dists_norm < 0.30).mean())
    f["ring_mid_ratio"] = float(((dists_norm >= 0.30) & (dists_norm < 0.65)).mean())
    f["ring_outer_ratio"] = float(((dists_norm >= 0.65) & (dists_norm <= 1.05)).mean())

    # çerçeve içi bileşenler (açık konturlarda konveks zarf içinden okunur)
    filled = np.zeros_like(ink)
    cv2.drawContours(filled, [ref_contour], -1, 1, -1)
    er = max(3, int((0.08 if is_closed else 0.11) * R))
    interior = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
    inner_ink = ink * interior
    n, lab, stats, cents = cv2.connectedComponentsWithStats(inner_ink, 8)
    min_area = max(4, int(0.0005 * H * W))
    comps = [(stats[i], cents[i]) for i in range(1, n) if stats[i][4] >= min_area]
    f["n_components"] = float(len(comps))
    if comps:
        areas = np.array([st[4] for st, _ in comps], dtype=float)
        f["comp_area_cv"] = float(areas.std() / areas.mean()) if areas.mean() > 0 else NAN
    radii = [math.hypot(c[0] - cx, c[1] - cy) / R for _, c in comps]
    peri = [c for (_, c), r in zip(comps, radii) if r > 0.45]
    if peri:
        pr = [math.hypot(c[0] - cx, c[1] - cy) / R for c in peri]
        f["comp_radius_mean"], f["comp_radius_std"] = float(np.mean(pr)), float(np.std(pr))
        ang = sorted(math.degrees(math.atan2(c[1] - cy, c[0] - cx)) % 360 for c in peri)
        gaps = np.diff(ang + [ang[0] + 360])
        f["max_angular_gap"] = float(gaps.max())
        f["digit_angle_cv"] = float(gaps.std() / gaps.mean()) if len(gaps) >= 2 and gaps.mean() > 0 else 0.0
    else:
        f["max_angular_gap"] = 360.0

    # akrep-yelkovan: merkeze yakın başlayan doğru parçaları
    lines = cv2.HoughLinesP(inner_ink * 255, 1, np.pi / 180, threshold=max(8, int(0.12 * R)),
                            minLineLength=int(0.20 * R), maxLineGap=int(0.07 * R) + 2)
    hands = []
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            d1, d2 = math.hypot(x1 - cx, y1 - cy), math.hypot(x2 - cx, y2 - cy)
            if min(d1, d2) < 0.28 * R:
                (nx, ny), (fx, fy) = ((x1, y1), (x2, y2)) if d1 < d2 else ((x2, y2), (x1, y1))
                hands.append((math.degrees(math.atan2(fy - cy, fx - cx)) % 360, max(d1, d2), min(d1, d2) / R))
    merged = []  # aynı yöndeki parçaları birleştir
    for a, L, cd in sorted(hands, key=lambda t: -t[1]):
        if all(min(abs(a - b), 360 - abs(a - b)) > 20 for b, _, _ in merged):
            merged.append((a, L, cd))
    f["n_hand_lines"] = float(len(merged))
    if merged:
        f["hand_center_dist"] = float(np.mean([cd for _, _, cd in merged]))
    if len(merged) >= 2:
        (a1, l1, _), (a2, l2, _) = merged[0], merged[1]
        d = abs(a1 - a2) % 360
        f["hand_angle_diff"] = float(min(d, 360 - d))
        f["hand_length_ratio"] = float(min(l1, l2) / max(l1, l2))

    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    skel = skeletonize(ink > 0)
    if skel.any():
        w = 2 * dist[skel]
        f["stroke_mean"], f["stroke_std"] = float(w.mean()), float(w.std())
        nb = convolve(skel.astype(int), np.ones((3, 3), int), mode="constant") - 1
        f["skel_endpoints"] = float(((nb == 1) & skel).sum())
        f["skel_branchpoints"] = float(((nb >= 3) & skel).sum())
    f["sym_lr"] = _flip_sym(ink, cx, cy, "lr")
    f["sym_ud"] = _flip_sym(ink, cx, cy, "ud")
    return {k: float(v) for k, v in f.items()}


def tex_features(gray: np.ndarray) -> dict[str, float]:
    f: dict[str, float] = {}
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    f.update({f"lbp_{i}": float(v) for i, v in enumerate(hist)})
    q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        v = float(np.nanmean(graycoprops(glcm, p)))
        f[f"glcm_{p.lower()}"] = v
    hu = cv2.HuMoments(cv2.moments(255 - gray)).ravel()
    f.update({f"hu_{i + 1}": float(-np.sign(h) * np.log10(abs(h))) if h != 0 else 0.0 for i, h in enumerate(hu)})
    h, _ = np.histogram(gray, bins=256, range=(0, 256))
    p = h[h > 0] / h.sum()
    f["entropy"] = float(-(p * np.log2(p)).sum())
    g = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(float) / 255
    for th in range(4):
        for fr in (0.1, 0.25):
            real, imag = gabor(g, frequency=fr, theta=th * np.pi / 4)
            mag = np.hypot(real, imag)
            f[f"gabor_t{th}_f{fr}_mean"] = float(mag.mean())
            f[f"gabor_t{th}_f{fr}_std"] = float(mag.std())
    hv = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    f.update({f"hog_{i}": float(v) for i, v in enumerate(hv)})
    return f


def compute_image_features(crop_bgr: np.ndarray, size: int, pcfg: dict) -> dict[str, float] | None:
    from cdt.preprocess import preprocess
    b = preprocess(crop_bgr, "P2", size, pcfg)
    g = preprocess(crop_bgr, "P1", size, pcfg)
    if not (b.valid and g.valid):
        return None
    return {**{f"geo_{k}": v for k, v in geo_features(b.image).items()},
            **{f"tex_{k}" if not k.startswith("hog_") else k: v for k, v in tex_features(g.image).items()}}


def feature_table(image_ids: list[str], groups: tuple[str, ...] = ("geo", "tex"), roi: str = "R0") -> pd.DataFrame:
    """image_id indeksli öznitelik tablosu; runs/cache altında önbelleklenir. Geçersiz görüntü satırı NaN."""
    from cdt.cli import roi_boxes
    from cdt.config import ROOT, load_yaml
    from cdt.data import load_image, load_manifest, resolve
    from cdt.roi import crop_clock
    pcfg, rcfg = load_yaml("configs/preprocess.yaml"), load_yaml("configs/roi.yaml")
    size = pcfg["sizes"]["handcrafted"]
    cache = ROOT / "runs" / "cache" / f"hand_v2_{roi}_{size}.parquet"
    if cache.exists():
        t = pd.read_parquet(cache)
    else:
        m = load_manifest(verify=False)
        boxes = roi_boxes(roi)
        rows = {}
        for r in m.itertuples():
            b = boxes.get(r.image_id)
            feats = None
            if b is not None:
                feats = compute_image_features(crop_clock(load_image(resolve(r.path)), b, rcfg["crop_margin"]),
                                               size, pcfg)
            rows[r.image_id] = feats or {}
        t = pd.DataFrame.from_dict(rows, orient="index")
        t.index.name = "image_id"
        cache.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(cache)
    keep = [c for c in t.columns if ("geo" in groups and c.startswith("geo_"))
            or ("tex" in groups and (c.startswith("tex_") or c.startswith("hog_")))]
    return t.loc[image_ids, keep]
