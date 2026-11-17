"""Görüntü yükleme, veri manifesti ve hash doğrulama."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from cdt.config import ROOT, load_yaml

NAME_RE = re.compile(r"IMG_(\d{8})_(\d{6})")
COLUMNS = ["image_id", "path", "label", "label_name", "session",
           "capture_time", "sha256", "width", "height", "file_kb"]


def load_image(path: Path | str) -> np.ndarray:
    """BGR uint8 görüntü; EXIF yönü uygulanmış. Tüm hat bu fonksiyondan yükler."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im)
    return np.ascontiguousarray(arr[:, :, ::-1])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(data_dir: Path | str, classes: dict[str, int] | None = None) -> pd.DataFrame:
    data_dir = Path(data_dir)
    classes = classes or load_yaml("configs/data.yaml")["classes"]
    rows = []
    for name, label in classes.items():
        for p in sorted((data_dir / name).glob("*.jpg")):
            m = NAME_RE.search(p.stem)
            with Image.open(p) as im:
                w, h = ImageOps.exif_transpose(im).size
            rows.append({
                "image_id": p.stem,
                "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                "label": int(label), "label_name": name,
                "session": m.group(1) if m else "", "capture_time": m.group(2) if m else "",
                "sha256": _sha256(p), "width": w, "height": h,
                "file_kb": round(p.stat().st_size / 1024, 1),
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df["image_id"].duplicated().any():
        raise ValueError("Aynı image_id birden çok kez var")
    return df


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def verify_manifest(df: pd.DataFrame, data_dir: Path | str) -> None:
    current = build_manifest(data_dir)
    a = df.set_index("image_id")["sha256"].to_dict()
    b = current.set_index("image_id")["sha256"].to_dict()
    missing, extra = set(a) - set(b), set(b) - set(a)
    changed = {k for k in set(a) & set(b) if a[k] != b[k]}
    if missing or extra or changed:
        raise ValueError(f"Veri manifestle uyuşmuyor: eksik={sorted(missing)}, "
                         f"fazla={sorted(extra)}, değişmiş={sorted(changed)}")


def load_manifest(verify: bool = True) -> pd.DataFrame:
    cfg = load_yaml("configs/data.yaml")
    df = pd.read_csv(ROOT / cfg["manifest"], dtype={"session": str, "capture_time": str})
    if verify:
        verify_manifest(df, ROOT / cfg["data_dir"])
    return df
