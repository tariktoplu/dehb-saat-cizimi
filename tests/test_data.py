import numpy as np
import pytest
from PIL import Image

from cdt.data import build_manifest, load_image, verify_manifest


def _jpeg(path, w=40, h=20, orientation=None, color=(200, 200, 200)):
    img = Image.new("RGB", (w, h), color)
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    img.save(path, "JPEG", exif=exif.tobytes())


def _dataset(tmp_path):
    for name in ["IMG_20220103_110529.jpg", "IMG_20220103_110600.jpg", "IMG_20220103_110700.jpg"]:
        (tmp_path / "dehb").mkdir(exist_ok=True)
        _jpeg(tmp_path / "dehb" / name)
    for name in ["IMG_20220309_173032.jpg", "IMG_20220103_115613.jpg"]:
        (tmp_path / "saglam").mkdir(exist_ok=True)
        _jpeg(tmp_path / "saglam" / name)
    return tmp_path


def test_load_image_applies_exif(tmp_path):
    p = tmp_path / "x.jpg"
    _jpeg(p, w=40, h=20, orientation=6)
    img = load_image(p)
    assert img.shape[:2] == (40, 20)  # 90° döndürülmüş: yükseklik 40, genişlik 20
    assert img.dtype == np.uint8 and img.shape[2] == 3


def test_manifest_columns_and_labels(tmp_path):
    df = build_manifest(_dataset(tmp_path))
    assert list(df.columns) == ["image_id", "path", "label", "label_name", "session",
                                "capture_time", "sha256", "width", "height", "file_kb"]
    assert df["label"].sum() == 3 and len(df) == 5
    row = df[df.image_id == "IMG_20220103_110529"].iloc[0]
    assert row.session == "20220103" and row.capture_time == "110529" and row.label_name == "dehb"


def test_verify_manifest_detects_change(tmp_path):
    d = _dataset(tmp_path)
    df = build_manifest(d)
    verify_manifest(df, d)
    _jpeg(d / "dehb" / "IMG_20220103_110529.jpg", color=(10, 10, 10))
    with pytest.raises(ValueError):
        verify_manifest(df, d)
    df = build_manifest(d)
    _jpeg(d / "saglam" / "IMG_20220103_120000.jpg")
    with pytest.raises(ValueError):
        verify_manifest(df, d)
