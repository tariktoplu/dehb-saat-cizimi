"""Kollar arasında paylaşılan yardımcılar: kırpılmış saat yükleme (bellek önbellekli)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from cdt.config import load_yaml


@lru_cache(maxsize=4)
def _manifest_paths() -> dict[str, str]:
    from cdt.data import load_manifest
    m = load_manifest(verify=False)
    return dict(zip(m.image_id, m.path))


@lru_cache(maxsize=4)
def _boxes(roi: str) -> dict:
    from cdt.cli import roi_boxes
    return roi_boxes(roi)


@lru_cache(maxsize=512)
def _page_small(image_id: str, max_side: int) -> np.ndarray:
    from cdt.data import load_image, resolve
    img = load_image(resolve(_manifest_paths()[image_id]))
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def load_page(image_id: str, max_side: int = 1600) -> np.ndarray:
    return _page_small(image_id, max_side)


def load_crop(image_id: str, roi: str = "R0", max_side: int = 2400) -> np.ndarray | None:
    """Kırpılmış saat (BGR). roi='yok' ise küçültülmüş tam sayfa. Kutu yoksa None."""
    from cdt.roi import crop_clock
    page = _page_small(image_id, max_side)
    if roi == "yok":
        return page
    box = _boxes(roi).get(image_id)
    if box is None:
        return None
    return crop_clock(page, box, load_yaml("configs/roi.yaml")["crop_margin"])
