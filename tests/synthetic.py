"""Testler için sentetik saat ve sayfa üreticisi. Sonuçları asla gerçek sonuç olarak raporlanmaz."""
from __future__ import annotations

import math

import cv2
import numpy as np


def make_clock(size: int = 512, n_digits: int = 12, hands: bool = True, seed: int = 0,
               digit_angles: list[float] | None = None, thickness: int = 4) -> np.ndarray:
    """Beyaz zeminde saat: dış daire, rakam yerine dolu kareler, iki akrep-yelkovan çizgisi. BGR."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 255, np.uint8)
    c = size // 2
    r = int(size * 0.42)
    cv2.circle(img, (c, c), r, (20, 20, 20), thickness)
    if digit_angles is None:
        digit_angles = [i * 360 / n_digits for i in range(n_digits)]
    s = max(4, size // 40)
    for a in digit_angles:
        t = math.radians(a - 90)
        x, y = int(c + 0.78 * r * math.cos(t)), int(c + 0.78 * r * math.sin(t))
        x += int(rng.integers(-2, 3))
        cv2.rectangle(img, (x - s, y - s), (x + s, y + s), (20, 20, 20), -1)
    if hands:
        for a, L in ((300, 0.45), (60, 0.65)):
            t = math.radians(a - 90)
            cv2.line(img, (c, c), (int(c + L * r * math.cos(t)), int(c + L * r * math.sin(t))),
                     (20, 20, 20), thickness)
    return img


def make_page(clock: np.ndarray, clutter: bool = True, seed: int = 0,
              page_hw: tuple[int, int] = (1600, 1200)) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Saati büyük bir sayfaya yerleştirir; etrafına yazı benzeri çizgiler ekler. (sayfa, gerçek kutu)."""
    rng = np.random.default_rng(seed)
    H, W = page_hw
    page = np.full((H, W, 3), 245, np.uint8)
    ch, cw = clock.shape[:2]
    y0 = int(rng.integers(H // 3, H - ch - 20))
    x0 = int(rng.integers(20, W - cw - 20))
    if clutter:
        for _ in range(40):  # yazı satırları: kısa yatay vuruş dizileri
            yy = int(rng.integers(20, H - 20))
            xx = int(rng.integers(20, W - 200))
            if y0 - 30 < yy < y0 + ch + 30 and x0 - 200 < xx < x0 + cw + 30:
                continue
            for k in range(int(rng.integers(3, 8))):
                x1 = xx + k * 25
                cv2.line(page, (x1, yy), (x1 + 15, yy + int(rng.integers(-6, 7))), (40, 40, 40), 3)
    page[y0:y0 + ch, x0:x0 + cw] = np.minimum(page[y0:y0 + ch, x0:x0 + cw], clock)
    box = ((x0 + cw / 2) / W, (y0 + ch / 2) / H, cw / W, ch / H)
    return page, box
