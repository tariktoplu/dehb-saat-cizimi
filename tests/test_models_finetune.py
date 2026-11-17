import numpy as np
import pytest
import torch

from cdt.models_finetune import (FinetuneCfg, build_model, fit_finetune, focal_loss, pos_weight_from,
                                 predict_finetune, unfreeze_stage2)
from tests.synthetic import make_clock


def _cfg(**k):
    base = dict(arch="mobilenet_v2", lr=1e-3, batch=4, max_epochs=2, patience=5, loss="wbce", stage2=False,
                stage2_lr=1e-4, stage2_epochs=1, augment="A0", size=64, pretrained=False, device="cpu")
    base.update(k)
    return FinetuneCfg(**base)


def test_backbone_frozen_in_stage1():
    m = build_model("mobilenet_v2", pretrained=False)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    assert all(p.requires_grad for p in m.head.parameters())


def test_stage2_unfreezes_only_last_blocks():
    m = build_model("mobilenet_v2", pretrained=False)
    unfreeze_stage2(m)
    blocks = list(m.backbone.children())
    assert all(p.requires_grad for b in blocks[-2:] for p in b.parameters())
    assert not any(p.requires_grad for b in blocks[:-2] for p in b.parameters())


def test_googlenet_only_last_layers_trainable():
    m = build_model("googlenet", pretrained=False)
    assert not any(p.requires_grad for p in m.backbone.parameters())


def test_focal_equals_bce_when_gamma_zero():
    logits, y = torch.randn(20), torch.randint(0, 2, (20,)).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert torch.allclose(focal_loss(logits, y, gamma=0.0), bce, atol=1e-6)


def test_pos_weight_from_fit_ids_only():
    labels = {"a": 1, "b": 1, "c": 1, "d": 0, "t": 0}
    assert pos_weight_from(["a", "b", "c", "d"], labels) == pytest.approx(1 / 3)


def test_smoke_two_epochs_on_synthetic_and_val_not_test():
    ids = [f"i{k}" for k in range(16)]
    labels = {i: int(k % 4 != 0) for k, i in enumerate(ids)}
    seen = set()

    def loader(i):
        seen.add(i)
        return make_clock(64, seed=int(i[1:]))[:, :, 0]
    fit, val, test = ids[:10], ids[10:13], ids[13:]
    model, hist = fit_finetune(_cfg(), fit, val, seed=0, labels=labels, loader=loader)
    assert seen <= set(fit) | set(val) and len(hist) >= 1
    p = predict_finetune(model, test, loader, _cfg())
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
