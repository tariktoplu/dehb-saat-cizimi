import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cdt.roi import (crop_clock, detect_clock_classic, export_blind, iou, load_roi_table,
                     read_yolo_boxes)
from cdt.config import load_yaml
from tests.synthetic import make_clock, make_page

CFG = load_yaml("configs/roi.yaml")


def test_blind_export_hides_labels(tmp_path):
    rows = []
    for i, name in enumerate(["dehb"] * 6 + ["saglam"] * 4):
        d = tmp_path / "data" / name
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"IMG_20220103_1100{i:02d}.jpg"
        Image.new("RGB", (60, 80), (200, 200, 200)).save(p)
        rows.append({"image_id": p.stem, "path": str(p), "label": int(name == "dehb")})
    m = pd.DataFrame(rows)
    out = tmp_path / "blind"
    bm = export_blind(m, out, map_path=tmp_path / "blind_map.csv", seed=42)
    names = sorted(x.name for x in out.iterdir())
    assert all(re.fullmatch(r"\d{4}\.jpg", n) for n in names) and len(names) == 10
    assert list(bm["image_id"]) != list(m["image_id"])
    for n in names:
        assert not re.search("dehb|saglam|IMG_", n)
    assert set(bm.columns) == {"blind_id", "image_id"}


def test_crop_is_square_and_contains_box():
    img = np.zeros((1000, 1000, 3), np.uint8)
    box = (0.5, 0.5, 0.4, 0.3)  # 400×300 piksel
    c = crop_clock(img, box, margin=0.10)
    assert c.shape[0] == c.shape[1]
    assert abs(c.shape[0] - 480) <= 2  # max(400,300) * 1.2


def test_crop_at_image_border_pads():
    img = np.zeros((500, 500, 3), np.uint8)
    c = crop_clock(img, (0.05, 0.05, 0.3, 0.3), margin=0.10)
    assert c.shape[0] == c.shape[1] and (c == 255).any()


def test_iou_known_values():
    a = (0.5, 0.5, 0.2, 0.2)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, (0.1, 0.1, 0.1, 0.1)) == 0.0
    assert iou((0.4, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) == pytest.approx(1 / 3)


@pytest.mark.parametrize("seed", range(5))
def test_classic_detector_finds_clock_among_clutter(seed):
    page, truth = make_page(make_clock(400, seed=seed), clutter=True, seed=seed)
    found = detect_clock_classic(page, CFG)
    assert found is not None and iou(found, truth) >= 0.7


def test_classic_detector_returns_none_on_blank_page():
    assert detect_clock_classic(np.full((1600, 1200, 3), 245, np.uint8), CFG) is None


def test_classic_detector_ignores_dark_desk_border():
    page, truth = make_page(make_clock(400, seed=2), clutter=True, seed=2)
    # Sayfanın sol ve üst kenarına koyu masa kenarı çizgisi ekle
    page[:35, :] = 35
    page[:, :35] = 35
    found = detect_clock_classic(page, CFG)
    assert found is not None and iou(found, truth) >= 0.7


def test_load_roi_table_rejects_zero_or_two_boxes(tmp_path):
    lab = tmp_path / "labels"
    lab.mkdir()
    bm = pd.DataFrame({"blind_id": ["0001", "0002"], "image_id": ["a", "b"]})
    (lab / "0001.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (lab / "0002.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n")
    with pytest.raises(ValueError, match="0002"):
        load_roi_table(lab, bm)
    (lab / "0002.txt").write_text("")
    with pytest.raises(ValueError, match="0002"):
        load_roi_table(lab, bm)
    (lab / "0002.txt").write_text("0 0.3 0.3 0.2 0.2\n")
    t = load_roi_table(lab, bm)
    assert list(t.columns) == ["image_id", "xc", "yc", "w", "h"] and len(t) == 2
    assert read_yolo_boxes(lab / "0001.txt") == [(0, (0.5, 0.5, 0.2, 0.2))]


def test_canvas_to_box_normalizes_and_clamps():
    from cdt.annotate import canvas_to_box
    assert canvas_to_box(100, 50, 300, 250, 400, 400) == pytest.approx((0.5, 0.375, 0.5, 0.5))
    assert canvas_to_box(300, 250, 100, 50, 400, 400) == pytest.approx((0.5, 0.375, 0.5, 0.5))
    assert canvas_to_box(-10, -10, 200, 200, 400, 400) == pytest.approx((0.25, 0.25, 0.5, 0.5))
    assert canvas_to_box(10, 10, 12, 12, 400, 400) is None
