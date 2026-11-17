"""YOLO11 kolları (danışmanın yöntemi, V00) ve YOLO tabanlı saat bulucu (R2). Spec Bölüm 6-Y.

Y1a: tezdeki çağrının birebir tekrarı (epochs=100, batch=16, imgsz=640, geri kalanı varsayılan).
Y1b, Y2–Y5, Y0: çevirme kapalı, açık optimizer.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np
import pandas as pd
import yaml

from cdt.config import ROOT, Experiment, load_yaml
from cdt.evaluate import register_arm

SAFE_DETECT = dict(optimizer="AdamW", lr0=0.001, patience=20, fliplr=0.0, flipud=0.0, mosaic=0.0, degrees=10.0,
                   translate=0.1, scale=0.15, shear=5.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3)
SAFE_CLS = dict(optimizer="AdamW", lr0=0.001, patience=20, fliplr=0.0, flipud=0.0, auto_augment=None,
                erasing=0.0, scale=0.15, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3)
BASE = dict(epochs=100, batch=16)
YOLO_OVERRIDES: dict[str, dict] = {
    "Y0": {"weights": "yolo11s.pt", "task": "detect", "imgsz": 640, "train": SAFE_DETECT},
    "Y1a": {"weights": "yolo11s.pt", "task": "detect", "imgsz": 640, "train": {}},
    "Y1b": {"weights": "yolo11s.pt", "task": "detect", "imgsz": 640, "train": SAFE_DETECT},
    "Y2": {"weights": "yolo11s-cls.pt", "task": "classify", "imgsz": 224, "train": SAFE_CLS, "source": "crop"},
    "Y3": {"weights": "yolo11s-cls.pt", "task": "classify", "imgsz": 640, "train": SAFE_CLS, "source": "page"},
    "Y4": {"weights": "yolo11n-cls.pt", "task": "classify", "imgsz": 224, "train": SAFE_CLS, "source": "crop"},
    "Y5": {"weights": "yolo11s-cls.pt", "task": "classify", "imgsz": 224, "train": SAFE_CLS, "source": "crop",
           "aug": "A2"},
}
DETECT_NAMES = {"tani": {0: "kontrol", 1: "dehb"}, "saat": {0: "saat"}}


def image_score_from_boxes(boxes: list[tuple[int, float]]) -> tuple[float, str]:
    """Spec 6-Y: s_d = en yüksek güvenli dehb kutusu, s_k = en yüksek kontrol; skor s_d/(s_d+s_k)."""
    sd = max([c for k, c in boxes if k == 1], default=0.0)
    sk = max([c for k, c in boxes if k == 0], default=0.0)
    if sd + sk == 0:
        return 0.5, "analiz_edilemedi"
    return float(sd / (sd + sk)), "ok"


def train_with_fallback(train_fn: Callable[[int], object], batch: int) -> tuple[object, bool]:
    import torch
    try:
        return train_fn(batch), False
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return train_fn(max(1, batch // 2)), True


def _default_page(i: str) -> np.ndarray:
    from cdt.predict_utils import load_page
    return load_page(i, 1600)


def _default_box(i: str):
    from cdt.predict_utils import _boxes
    return _boxes("R0")[i]


def write_detect_dataset(fit: pd.DataFrame, val: pd.DataFrame, out_dir: Path, class_mode: Literal["saat", "tani"],
                         page_loader=None, box_lookup=None) -> Path:
    page_loader, box_lookup = page_loader or _default_page, box_lookup or _default_box
    for split, df in (("train", fit), ("val", val)):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in df.itertuples():
            cv2.imwrite(str(out_dir / "images" / split / f"{r.image_id}.jpg"), page_loader(r.image_id))
            cls = int(r.label) if class_mode == "tani" else 0
            b = box_lookup(r.image_id)
            (out_dir / "labels" / split / f"{r.image_id}.txt").write_text(
                f"{cls} " + " ".join(f"{v:.6f}" for v in b) + "\n")
    data = out_dir / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(out_dir), "train": "images/train", "val": "images/val",
                                    "names": DETECT_NAMES[class_mode]}, allow_unicode=True))
    return data


def _default_crop(i: str) -> np.ndarray:
    from cdt.predict_utils import load_crop
    from cdt.preprocess import preprocess
    r = preprocess(load_crop(i, "R0"), "P1", 224, load_yaml("configs/preprocess.yaml"))
    return r.image if r.valid else None


def write_cls_dataset(fit: pd.DataFrame, val: pd.DataFrame, out_dir: Path, crop_loader=None,
                      aug: str | None = None) -> Path:
    crop_loader = crop_loader or _default_crop
    for split, df in (("train", fit), ("val", val)):
        for r in df.itertuples():
            cls = "dehb" if int(r.label) == 1 else "kontrol"
            d = out_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            img = crop_loader(r.image_id)
            if img is None:
                continue
            cv2.imwrite(str(d / f"{r.image_id}.jpg"), img)
            if aug and split == "train":
                from cdt.augment import _image_seed, augment_n, copies_per_class
                for k, a in enumerate(augment_n(img, aug, copies_per_class(int(r.label)), _image_seed(r.image_id, aug))):
                    cv2.imwrite(str(d / f"{r.image_id}#{k}.jpg"), a)
    return out_dir


def _page_for_cls(i: str) -> np.ndarray:
    from cdt.predict_utils import load_page
    return load_page(i, 1024)


def _fit_yolo(cfg: dict, data: Path, workdir: Path, seed: int) -> tuple[Path, bool]:
    from ultralytics import YOLO

    def go(batch):
        model = YOLO(cfg["weights"])
        model.train(data=str(data), imgsz=cfg["imgsz"], epochs=BASE["epochs"], batch=batch, seed=seed,
                     project=str(workdir), name="fit", exist_ok=True, verbose=False, plots=False, workers=2,
                     **cfg["train"])
        return workdir / "fit" / "weights" / "best.pt"
    return train_with_fallback(go, BASE["batch"])


def _raw_log(exp_id: str, seed: int, rows: list[dict], fallback: bool) -> None:
    d = ROOT / "runs" / "cache" / "yolo_raw"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(batch_fallback=fallback).to_csv(d / f"{exp_id}_{seed}.csv", index=False)


@register_arm("Y")
def arm_y(exp: Experiment, train: pd.DataFrame, test_ids: list[str], seed: int) -> pd.DataFrame:
    from ultralytics import YOLO

    from cdt.splits import early_stop_split
    cfg = YOLO_OVERRIDES[exp.id.split("@")[0]]
    fit_ids, val_ids = early_stop_split(list(train.image_id), train.label.to_numpy(), 0.2, seed)
    lab = train.set_index("image_id")["label"]
    fit = pd.DataFrame({"image_id": fit_ids, "label": lab[fit_ids].to_numpy()})
    val = pd.DataFrame({"image_id": val_ids, "label": lab[val_ids].to_numpy()})
    work = Path(tempfile.mkdtemp(prefix=f"yolo_{exp.id}_", dir=ROOT / "runs" / "cache"))
    try:
        rows = []
        if cfg["task"] == "detect":
            data = write_detect_dataset(fit, val, work / "ds", "tani")
            weights, fb = _fit_yolo(cfg, data, work, seed)
            model = YOLO(str(weights))
            out = []
            for i in test_ids:
                res = model.predict(_default_page(i), imgsz=cfg["imgsz"], conf=0.001, verbose=False)[0]
                boxes = [(int(c), float(s)) for c, s in zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy())]
                s, st = image_score_from_boxes(boxes)
                s25, st25 = image_score_from_boxes([b for b in boxes if b[1] >= 0.25])
                rows.append({"image_id": i, "score": s, "score_conf25": s25, "status_conf25": st25,
                             "n_boxes": len(boxes)})
                out.append((i, s, st))
        else:
            loader = _default_crop if cfg.get("source", "crop") == "crop" else _page_for_cls
            data = write_cls_dataset(fit, val, work / "ds", crop_loader=loader, aug=cfg.get("aug"))
            weights, fb = _fit_yolo(cfg, data, work, seed)
            model = YOLO(str(weights))
            dehb_idx = [k for k, v in model.names.items() if v == "dehb"][0]
            out = []
            for i in test_ids:
                img = loader(i)
                if img is None:
                    out.append((i, 0.5, "analiz_edilemedi"))
                    continue
                p = float(model.predict(img, imgsz=cfg["imgsz"], verbose=False)[0].probs.data[dehb_idx])
                rows.append({"image_id": i, "score": p})
                out.append((i, p, "ok"))
        _raw_log(exp.id, seed, rows, fb)
        res = pd.DataFrame(out, columns=["image_id", "y_prob", "status"])
        res.attrs["batch_fallback"] = fb
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def detect_clock_yolo(img_bgr: np.ndarray, weights: Path):
    from ultralytics import YOLO
    res = YOLO(str(weights)).predict(img_bgr, imgsz=640, conf=0.05, verbose=False)[0]
    if len(res.boxes) == 0:
        return None
    k = int(res.boxes.conf.argmax())
    return tuple(float(v) for v in res.boxes.xywhn[k].cpu().numpy())


def run_y0(repeat: int = 0) -> Path:
    """Saat dedektörünü her dış fold'un eğitim kısmında eğitir, fold dışı kutuları yazar (R2)."""
    import datetime as dt

    from cdt.evaluate import _load_inputs
    from cdt.splits import early_stop_split, iter_folds
    manifest, splits = _load_inputs()
    lab = manifest.set_index("image_id")["label"]
    out = ROOT / "runs" / f"{dt.date.today():%Y%m%d}_Y0_splits_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep, fold, tr, te in iter_folds(splits, manifest, [repeat]):
        fit_ids, val_ids = early_stop_split(tr, lab[tr].to_numpy(), 0.2, 42 + fold)
        work = Path(tempfile.mkdtemp(prefix="yolo_Y0_", dir=ROOT / "runs" / "cache"))
        try:
            data = write_detect_dataset(pd.DataFrame({"image_id": fit_ids, "label": 0}),
                                        pd.DataFrame({"image_id": val_ids, "label": 0}), work / "ds", "saat")
            weights, _ = _fit_yolo(YOLO_OVERRIDES["Y0"], data, work, 42 + fold)
            for i in te:
                b = detect_clock_yolo(_default_page(i), weights)
                rows.append({"image_id": i, "fold": fold, "found": b is not None,
                             **dict(zip(["xc", "yc", "w", "h"], b or (None,) * 4))})
            if fold == 0:
                (ROOT / "models").mkdir(exist_ok=True)
                shutil.copy(weights, ROOT / "models" / "y0_saat_fold0.pt")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    pd.DataFrame(rows).to_csv(out / "boxes.csv", index=False)
    return out
