"""Açıklanabilirlik: Grad-CAM, ısı haritası enerjisinin saat kutusu içindeki oranı, öznitelik önemi."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.inspection import permutation_importance

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def gradcam(model: torch.nn.Module, image: np.ndarray, target_layer: torch.nn.Module, size: int = 224) -> np.ndarray:
    """Tek çıkışlı (logit) model için Grad-CAM; girdiyle aynı boyutta [0, 1] ısı haritası."""
    h, w = image.shape[:2]
    img = np.repeat(image[:, :, None], 3, 2) if image.ndim == 2 else image
    x = (cv2.resize(img, (size, size)).astype(np.float32) / 255 - MEAN) / STD
    t = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0)
    dev = next(model.parameters()).device
    t = t.to(dev)
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        model.eval()
        model.zero_grad()
        out = model(t).reshape(-1)[0]
        out.backward()
    finally:
        h1.remove()
        h2.remove()
    a, g = acts["a"][0].detach(), grads["g"][0].detach()
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0)).cpu().numpy()
    cam = cv2.resize(cam, (w, h))
    return (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() else np.zeros((h, w))


def energy_inside_box(heatmap: np.ndarray, box) -> float:
    total = float(heatmap.sum())
    if total <= 0:
        return float("nan")
    H, W = heatmap.shape
    xc, yc, bw, bh = box
    x0, y0 = max(0, int((xc - bw / 2) * W)), max(0, int((yc - bh / 2) * H))
    x1, y1 = min(W, int(np.ceil((xc + bw / 2) * W))), min(H, int(np.ceil((yc + bh / 2) * H)))
    return float(heatmap[y0:y1, x0:x1].sum() / total)


def feature_importance_from(X: pd.DataFrame, y: np.ndarray, folds, model: str = "lr", seed: int = 42) -> pd.DataFrame:
    """Fold'lar üzerinden standartlaştırılmış LR katsayısı ve permütasyon önemi (test kısmında AUC düşüşü)."""
    from cdt.models_classic import make_pipeline
    cols = [c for c in X.columns if not c.startswith("hog_")]
    coefs, perms = [], []
    for tr, te in folds:
        pipe = make_pipeline(model, seed=seed).fit(X.iloc[tr][cols], y[tr])
        if model == "lr":
            coefs.append(pipe.named_steps["clf"].coef_.ravel())
        if len(set(y[te])) == 2:
            pi = permutation_importance(pipe, X.iloc[te][cols], y[te], scoring="roc_auc", n_repeats=20,
                                        random_state=seed)
            perms.append(pi.importances_mean)
    out = pd.DataFrame({"feature": cols})
    if coefs:
        c = np.array(coefs)
        out["coef_mean"], out["coef_sd"], out["coef_abs_mean"] = c.mean(0), c.std(0), np.abs(c).mean(0)
    if perms:
        p = np.array(perms)
        out["perm_auc_drop_mean"], out["perm_auc_drop_sd"] = p.mean(0), p.std(0)
    return out


def feature_importance(exp_id: str = "H1", roi: str = "R0", repeat: int = 0) -> pd.DataFrame:
    from cdt.config import get_experiment
    from cdt.evaluate import _load_inputs
    from cdt.features_handcrafted import feature_table
    from cdt.splits import iter_folds
    exp = get_experiment(exp_id)
    manifest, splits = _load_inputs()
    ids = list(manifest.image_id)
    X = feature_table(ids, tuple(exp.ozellik.split("+")), roi=roi)
    y = manifest.label.to_numpy()
    pos = {i: k for k, i in enumerate(ids)}
    folds = [([pos[i] for i in tr], [pos[i] for i in te]) for _, _, tr, te in iter_folds(splits, manifest, [repeat])]
    return feature_importance_from(X, y, folds, exp.model)
