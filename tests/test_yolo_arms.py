import numpy as np
import pandas as pd
import pytest
import yaml

from cdt.yolo_arms import (YOLO_OVERRIDES, image_score_from_boxes, train_with_fallback,
                           write_cls_dataset, write_detect_dataset)
from tests.synthetic import make_clock, make_page


def test_image_score_rules():
    assert image_score_from_boxes([(1, 0.8), (0, 0.2)]) == (pytest.approx(0.8), "ok")
    assert image_score_from_boxes([(1, 0.6)]) == (1.0, "ok")
    assert image_score_from_boxes([(0, 0.7)]) == (0.0, "ok")
    assert image_score_from_boxes([]) == (0.5, "analiz_edilemedi")
    assert image_score_from_boxes([(1, 0.3), (1, 0.6), (0, 0.2)]) == (pytest.approx(0.75), "ok")


def _loaders():
    pages = {i: make_page(make_clock(300, seed=k), seed=k) for k, i in enumerate(["a", "b", "c", "d"])}
    return (lambda i: pages[i][0]), (lambda i: pages[i][1]), (lambda i: make_clock(200))


def test_detect_dataset_layout_and_names(tmp_path):
    page, box, _ = _loaders()
    fit = pd.DataFrame({"image_id": ["a", "b"], "label": [1, 0]})
    val = pd.DataFrame({"image_id": ["c"], "label": [1]})
    data = write_detect_dataset(fit, val, tmp_path, "tani", page_loader=page, box_lookup=box)
    cfg = yaml.safe_load(data.read_text())
    assert cfg["names"] == {0: "kontrol", 1: "dehb"}
    lab = (tmp_path / "labels" / "train" / "a.txt").read_text().split()
    assert lab[0] == "1" and (tmp_path / "labels" / "train" / "b.txt").read_text().split()[0] == "0"
    assert (tmp_path / "images" / "val" / "c.jpg").exists()
    assert not (tmp_path / "images" / "train" / "c.jpg").exists()
    write_detect_dataset(fit, val, tmp_path / "s", "saat", page_loader=page, box_lookup=box)
    assert (tmp_path / "s" / "labels" / "train" / "a.txt").read_text().split()[0] == "0"


def test_no_test_ids_in_written_dataset(tmp_path):
    _, _, crop = _loaders()
    fit = pd.DataFrame({"image_id": ["a", "b"], "label": [1, 0]})
    val = pd.DataFrame({"image_id": ["c"], "label": [0]})
    root = write_cls_dataset(fit, val, tmp_path, crop_loader=crop, aug=None)
    names = {p.stem for p in root.rglob("*.jpg")}
    assert names == {"a", "b", "c"} and "d" not in names
    assert (root / "train" / "dehb" / "a.jpg").exists() and (root / "val" / "kontrol" / "c.jpg").exists()


def test_overrides_disable_flips_except_y1a():
    for k, v in YOLO_OVERRIDES.items():
        if k == "Y1a":
            assert "fliplr" not in v["train"]
        else:
            assert v["train"]["fliplr"] == 0 and v["train"]["flipud"] == 0, k


def test_override_keys_exist_in_ultralytics_defaults():
    from ultralytics.cfg import DEFAULT_CFG_DICT
    for k, v in YOLO_OVERRIDES.items():
        assert set(v["train"]) <= set(DEFAULT_CFG_DICT), (k, set(v["train"]) - set(DEFAULT_CFG_DICT))


def test_batch_fallback_recorded():
    import torch
    calls = []

    def fake(batch):
        calls.append(batch)
        if batch == 16:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"
    res, used = train_with_fallback(fake, 16)
    assert res == "ok" and used is True and calls == [16, 8]
    res, used = train_with_fallback(lambda b: "ok", 16)
    assert used is False
