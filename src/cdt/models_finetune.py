"""İnce ayar kolları T1–T4 (spec Bölüm 6-T). Erken durdurma dış eğitim kısmından ayrılan iç doğrulamayla."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from cdt.config import Experiment, load_yaml
from cdt.evaluate import register_arm

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Net(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module, pool: bool):
        super().__init__()
        self.backbone, self.head, self.pool = backbone, head, pool

    def forward(self, x):
        f = self.backbone(x)
        if self.pool:
            f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.head(f).squeeze(1)


def build_model(arch: str, head: str = "gap_dense128_do05", pretrained: bool = True) -> Net:
    import torchvision.models as tvm
    w = "DEFAULT" if pretrained else None
    torch.manual_seed(0)
    if arch == "mobilenet_v2":
        bb = tvm.mobilenet_v2(weights=w).features
        hd = nn.Sequential(nn.Linear(1280, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 1))
        net = Net(bb, hd, pool=True)
    elif arch == "googlenet":
        g = tvm.googlenet(weights=w) if pretrained else tvm.googlenet(weights=None, aux_logits=False, init_weights=True)
        g.fc = nn.Identity()
        net = Net(g, nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 1)), pool=False)
    else:
        raise ValueError(arch)
    for p in net.backbone.parameters():
        p.requires_grad = False
    return net


def unfreeze_stage2(net: Net, n_blocks: int = 2) -> None:
    for b in list(net.backbone.children())[-n_blocks:]:
        for p in b.parameters():
            p.requires_grad = True


def focal_loss(logits: torch.Tensor, y: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pt = torch.exp(-bce)
    return ((1 - pt) ** gamma * bce).mean()


def pos_weight_from(fit_ids: list[str], labels: dict) -> float:
    y = np.array([labels[i] for i in fit_ids])
    return float((y == 0).sum() / max((y == 1).sum(), 1))


@dataclass
class FinetuneCfg:
    arch: str
    lr: float
    batch: int
    max_epochs: int
    patience: int
    loss: str
    stage2: bool
    stage2_lr: float
    stage2_epochs: int
    augment: str
    size: int = 224
    pretrained: bool = True
    device: str | None = None


def _to_tensor(imgs: list[np.ndarray]) -> torch.Tensor:
    x = np.stack([np.repeat(i[:, :, None], 3, 2) if i.ndim == 2 else i for i in imgs]).astype(np.float32) / 255
    return (torch.from_numpy(x.transpose(0, 3, 1, 2)) - MEAN) / STD


def _epochs(net, opt, cfg, fit_ids, val_ids, labels, imgs, lossf, max_ep, rng, hist):
    from cdt.augment import get_augmenter
    aug = get_augmenter(cfg.augment, int(rng.integers(1 << 30)))
    dev = next(net.parameters()).device
    best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
    yv = torch.tensor([labels[i] for i in val_ids], dtype=torch.float32, device=dev)
    for ep in range(max_ep):
        net.train()
        order = rng.permutation(len(fit_ids))
        tl = []
        for k in range(0, len(order), cfg.batch):
            ids = [fit_ids[j] for j in order[k:k + cfg.batch]]
            x = _to_tensor([aug(imgs[i]) for i in ids]).to(dev)
            y = torch.tensor([labels[i] for i in ids], dtype=torch.float32, device=dev)
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
            tl.append(loss.item())
        net.eval()
        with torch.no_grad():
            vl = lossf(net(_to_tensor([imgs[i] for i in val_ids]).to(dev)), yv).item()
        hist.append({"epoch": len(hist), "train_loss": float(np.mean(tl)), "val_loss": vl})
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)


def fit_finetune(cfg: FinetuneCfg, fit_ids: list[str], val_ids: list[str], seed: int, labels: dict,
                 loader) -> tuple[Net, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(cfg.arch, pretrained=cfg.pretrained).to(dev)
    imgs = {i: loader(i) for i in list(fit_ids) + list(val_ids)}
    pw = torch.tensor(pos_weight_from(fit_ids, labels), device=dev)
    if cfg.loss == "focal":
        lossf = lambda lg, y: focal_loss(lg, y, 2.0)
    else:
        lossf = lambda lg, y: nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)
    hist: list[dict] = []
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=cfg.lr)
    _epochs(net, opt, cfg, fit_ids, val_ids, labels, imgs, lossf, cfg.max_epochs, rng, hist)
    if cfg.stage2:
        unfreeze_stage2(net)
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=cfg.stage2_lr)
        _epochs(net, opt, cfg, fit_ids, val_ids, labels, imgs, lossf, cfg.stage2_epochs, rng, hist)
    return net, hist


def predict_finetune(net: Net, ids: list[str], loader, cfg: FinetuneCfg) -> np.ndarray:
    dev = next(net.parameters()).device
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(_to_tensor([loader(i) for i in ids]).to(dev))).cpu().numpy()


T_CFGS = {
    "T1": dict(arch="mobilenet_v2", lr=1e-3, batch=16, max_epochs=50, patience=10, loss="wbce", stage2=False),
    "T2": dict(arch="mobilenet_v2", lr=1e-3, batch=16, max_epochs=50, patience=10, loss="wbce", stage2=True),
    "T3": dict(arch="googlenet", lr=1e-4, batch=20, max_epochs=100, patience=15, loss="wbce", stage2=False),
    "T4": dict(arch="mobilenet_v2", lr=1e-3, batch=16, max_epochs=50, patience=10, loss="focal", stage2=False),
}


@register_arm("T")
def arm_t(exp: Experiment, train: pd.DataFrame, test_ids: list[str], seed: int) -> pd.DataFrame:
    import json

    from cdt.config import ROOT
    from cdt.predict_utils import load_crop
    from cdt.preprocess import preprocess
    from cdt.splits import early_stop_split
    pcfg = load_yaml("configs/preprocess.yaml")
    size = pcfg["sizes"]["cnn"]

    def loader(i):
        r = preprocess(load_crop(i, exp.roi), exp.preprocess, size, pcfg)
        return r.image if r.valid else None
    labels = dict(zip(train.image_id, train.label.astype(int)))
    valid = {i for i in list(train.image_id) + list(test_ids) if loader(i) is not None}
    tr = [i for i in train.image_id if i in valid]
    fit, val = early_stop_split(tr, np.array([labels[i] for i in tr]), 0.2, seed)
    cfg = FinetuneCfg(**T_CFGS[exp.id.split("@")[0]], stage2_lr=1e-4, stage2_epochs=30, augment=exp.augment, size=size)
    net, hist = fit_finetune(cfg, fit, val, seed, labels, loader)
    ok = [i for i in test_ids if i in valid]
    p = predict_finetune(net, ok, loader, cfg) if ok else np.array([])
    d = ROOT / "runs" / "cache" / "curves"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(d / f"{exp.id}_{seed}.csv", index=False)
    out = pd.DataFrame({"image_id": test_ids, "y_prob": 0.5, "status": "analiz_edilemedi"}).set_index("image_id")
    out.loc[ok, "y_prob"], out.loc[ok, "status"] = p, "ok"
    return out.reset_index()
