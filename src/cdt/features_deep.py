"""Donmuş ImageNet gövdelerinden öznitelik çıkarımı ve F kolları (spec Bölüm 6-F).

Tekli ve çoklu gövde füzyonu (örn. densenet121+efficientnet_b0+geo+tex) desteklenir.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from cdt.config import ROOT, Experiment, load_yaml
from cdt.evaluate import register_arm

BACKBONES = {"resnet50": 2048, "mobilenet_v2": 1280, "densenet121": 1024, "efficientnet_b0": 1280,
             "googlenet": 1024, "vit_b_16": 768}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def to_rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(img[:, :, None], 3, axis=2) if img.ndim == 2 else img


@lru_cache(maxsize=4)
def _model(backbone: str, pretrained: bool, device: str):
    import torch
    import torchvision.models as tvm
    w = "DEFAULT" if pretrained else None
    torch.manual_seed(0)  # pretrained=False yalnızca testlerde; başlatma deterministik
    if backbone == "resnet50":
        m = tvm.resnet50(weights=w); m.fc = torch.nn.Identity()
    elif backbone == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=w); m.classifier = torch.nn.Identity()
    elif backbone == "densenet121":
        m = tvm.densenet121(weights=w); m.classifier = torch.nn.Identity()
    elif backbone == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=w); m.classifier = torch.nn.Identity()
    elif backbone == "googlenet":
        m = tvm.googlenet(weights=w, aux_logits=False, init_weights=not pretrained) if not pretrained \
            else tvm.googlenet(weights=w)
        m.fc = torch.nn.Identity()
    elif backbone == "vit_b_16":
        m = tvm.vit_b_16(weights=w); m.heads = torch.nn.Identity()
    else:
        raise ValueError(backbone)
    return m.eval().to(device)


def embed(images: list[np.ndarray], backbone: str, device: str | None = None, pretrained: bool = True,
          batch: int = 16) -> np.ndarray:
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = _model(backbone, pretrained, device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = np.stack([(to_rgb(im).astype(np.float32) / 255 - MEAN) / STD for im in images[i:i + batch]])
            t = torch.from_numpy(x.transpose(0, 3, 1, 2)).float().to(device)
            out.append(m(t).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def cache_path(backbone: str, pre: str, size: int, roi: str, extra: str = "") -> Path:
    return ROOT / "runs" / "cache" / f"emb_{backbone}_{pre}_{size}_{roi}{extra}.parquet"


def _prep(crop: np.ndarray | None, pre: str, size: int) -> np.ndarray | None:
    from cdt.preprocess import preprocess
    if crop is None:
        return None
    r = preprocess(crop, pre, size, load_yaml("configs/preprocess.yaml"))
    return r.image if r.valid else None


def _embed_cached(keys: list[str], loader, backbone: str, path: Path) -> pd.DataFrame:
    store = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    todo = [k for k in keys if k not in store.index]
    if todo:
        imgs = {k: loader(k) for k in todo}
        ok = [k for k in todo if imgs[k] is not None]
        new = pd.DataFrame(np.nan, index=todo, columns=[f"emb_{i}" for i in range(BACKBONES[backbone])])
        if ok:
            new.loc[ok] = embed([imgs[k] for k in ok], backbone)
        store = pd.concat([store, new])
        path.parent.mkdir(parents=True, exist_ok=True)
        store.to_parquet(path)
    return store.loc[keys]


def embedding_table(image_ids: list[str], backbone: str, pre_variant: str, size: int = 224,
                    roi: str = "R0") -> pd.DataFrame:
    from cdt.predict_utils import load_crop
    return _embed_cached(list(image_ids), lambda i: _prep(load_crop(i, roi), pre_variant, size), backbone,
                         cache_path(backbone, pre_variant, size, roi))


def aug_embedding_table(train: pd.DataFrame, backbone: str, pre: str, aug: str, size: int,
                        roi: str) -> tuple[pd.DataFrame, np.ndarray]:
    from cdt.augment import _image_seed, augment_n, copies_per_class
    from cdt.predict_utils import load_crop
    heavy = aug.endswith("_heavy")
    keys, ys = [], []
    for r in train.itertuples():
        n = copies_per_class(int(r.label), heavy=heavy)
        keys += [f"{r.image_id}#{k}" for k in range(n)]
        ys += [int(r.label)] * n

    @lru_cache(maxsize=64)
    def copies(iid: str, n: int):
        return augment_n(load_crop(iid, roi), aug, n, _image_seed(iid, aug))

    label_map = dict(zip(train.image_id, train.label.astype(int)))

    def loader(key: str):
        iid, k = key.split("#")
        n = copies_per_class(label_map[iid], heavy=heavy)
        return _prep(copies(iid, n)[int(k)], pre, size)
    t = _embed_cached(keys, loader, backbone, cache_path(backbone, pre, size, roi, f"_{aug}"))
    return t, np.array(ys)


def tta_embedding_tables(image_ids: list[str], backbone: str, pre: str, size: int, roi: str) -> list[pd.DataFrame]:
    from cdt.augment import tta_views
    from cdt.predict_utils import load_crop
    angles = load_yaml("configs/augment.yaml")["tta_angles"]
    out = []
    for j, a in enumerate(angles):
        def loader(i, j=j):
            c = load_crop(i, roi)
            return None if c is None else _prep(tta_views(c, angles)[j], pre, size)
        out.append(_embed_cached(list(image_ids), loader, backbone, cache_path(backbone, pre, size, roi, f"_tta{a}")))
    return out


def masked_page_table(image_ids: list[str], backbone: str, pre: str, size: int, roi: str) -> pd.DataFrame:
    """K2: saat kutusu maskelenmiş tam sayfanın öznitelikleri (sayfa beyazla kareye doldurulur)."""
    from cdt.ensemble import mask_clock
    from cdt.predict_utils import _boxes, load_page

    def loader(i):
        page = load_page(i, 1024)
        b = _boxes(roi).get(i)
        if b is None:
            return None
        page = mask_clock(page, b)
        h, w = page.shape[:2]
        s = max(h, w)
        sq = np.full((s, s, 3), 255, np.uint8)
        sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = page
        return _prep(sq, pre, size)
    return _embed_cached(list(image_ids), loader, backbone, cache_path(backbone, pre, size, f"masked{roi}"))


def combine_features(emb: pd.DataFrame, hand: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([emb, hand.loc[emb.index]], axis=1)


def build_feature_matrix(ids: list[str], ozellik: str, preprocess: str, roi: str, size: int = 224) -> pd.DataFrame:
    """Tek veya çoklu CNN gövdesi + el yapımı (geo/tex) özniteliklerini birleştirir."""
    parts = ozellik.split("+")
    bb_parts = [p.replace("_tta", "") for p in parts if p not in ("geo", "tex")]
    hand_parts = tuple(p for p in parts if p in ("geo", "tex"))
    blocks = []
    for bb in bb_parts:
        df_b = embedding_table(ids, bb, preprocess, size, roi)
        if len(bb_parts) > 1:
            df_b = df_b.add_prefix(f"{bb}_")
        blocks.append(df_b)
    if hand_parts:
        from cdt.features_handcrafted import feature_table
        blocks.append(feature_table(ids, hand_parts, roi=roi))
    return pd.concat(blocks, axis=1) if len(blocks) > 1 else blocks[0]


def build_aug_matrix(train_df: pd.DataFrame, ozellik: str, preprocess: str, aug: str, roi: str,
                     size: int = 224, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Çoklu gövde ve el yapımı öznitelikler için artırılmış eğitim matrisini üretir."""
    parts = ozellik.split("+")
    bb_parts = [p.replace("_tta", "") for p in parts if p not in ("geo", "tex")]
    hand_parts = tuple(p for p in parts if p in ("geo", "tex"))
    blocks = []
    ys = None
    for bb in bb_parts:
        df_b, y_b = aug_embedding_table(train_df, bb, preprocess, aug, size, roi)
        if len(bb_parts) > 1:
            df_b = df_b.add_prefix(f"{bb}_")
        blocks.append(df_b)
        ys = y_b
    if hand_parts:
        from cdt.augment import augmented_feature_rows
        Xa, ya = augmented_feature_rows(train_df, aug, roi, seed)
        keep = [c for c in Xa.columns if ("geo" in hand_parts and c.startswith("geo_"))
                or ("tex" in hand_parts and (c.startswith("tex_") or c.startswith("hog_")))]
        blocks.append(Xa[keep])
        if ys is None:
            ys = ya
    return (pd.concat(blocks, axis=1) if len(blocks) > 1 else blocks[0]), ys


@register_arm("F")
def arm_f(exp: Experiment, train: pd.DataFrame, test_ids: list[str], seed: int) -> pd.DataFrame:
    from cdt.models_classic import _grid, fit_predict_nested, make_pipeline, calibrate_to_half
    size = load_yaml("configs/preprocess.yaml")["sizes"]["cnn"]
    parts = exp.ozellik.split("+")
    use_tta = any(p.endswith("_tta") for p in parts)
    bb_parts = [p.replace("_tta", "") for p in parts if p not in ("geo", "tex")]
    ids = list(train.image_id) + list(test_ids)
    X = build_feature_matrix(ids, exp.ozellik, exp.preprocess, exp.roi, size)
    invalid = X.isna().all(axis=1)
    tr = [i for i in train.image_id if not invalid[i]]
    y = train.set_index("image_id").loc[tr, "label"].to_numpy()
    X_tr = X.loc[tr]
    if exp.augment != "A0":
        Xa, ya = build_aug_matrix(train[train.image_id.isin(tr)], exp.ozellik, exp.preprocess,
                                  exp.augment, exp.roi, size, seed)
        X_tr, y = pd.concat([X_tr, Xa[X_tr.columns]]), np.concatenate([y, ya])
    ok = [i for i in test_ids if not invalid[i]]
    imb = exp.dengesizlik if exp.dengesizlik and exp.dengesizlik != "yok" else "class_weight"
    if use_tta and len(bb_parts) == 1 and len(parts) == 1:
        _, best, thr = fit_predict_nested(X_tr, y, X.loc[ok], exp.model, _grid(exp.model),
                                          seed=seed, imbalance=imb, return_threshold=True)
        pipe = make_pipeline(exp.model, imb, seed=seed).set_params(**best).fit(X_tr, y)
        views = tta_embedding_tables(ok, bb_parts[0], exp.preprocess, size, exp.roi)
        p = np.mean([pipe.predict_proba(v.loc[ok])[:, 1] for v in views], axis=0)
        if any(k in imb for k in ("youden", "f1macro")):
            p = calibrate_to_half(p, thr)
    else:
        p, _ = fit_predict_nested(X_tr, y, X.loc[ok], exp.model, _grid(exp.model), seed=seed, imbalance=imb)
    out = pd.DataFrame({"image_id": test_ids, "y_prob": 0.5, "status": "analiz_edilemedi"}).set_index("image_id")
    out.loc[ok, "y_prob"], out.loc[ok, "status"] = p, "ok"
    return out.reset_index()
