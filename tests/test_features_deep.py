import numpy as np
import pandas as pd
import pytest

from cdt.features_deep import BACKBONES, cache_path, combine_features, embed, to_rgb
from tests.synthetic import make_clock


@pytest.mark.slow
@pytest.mark.parametrize("bb", list(BACKBONES))
def test_embedding_dims(bb):
    e = embed([make_clock(224)[:, :, 0]], bb, device="cpu")
    assert e.shape == (1, BACKBONES[bb])


def test_embed_is_deterministic_in_eval_mode():
    imgs = [make_clock(224)[:, :, 0], make_clock(224, seed=3)[:, :, 0]]
    a = embed(imgs, "resnet50", device="cpu", pretrained=False)
    b = embed(imgs, "resnet50", device="cpu", pretrained=False)
    assert a.shape == (2, 2048) and np.allclose(a, b)


def test_to_rgb_handles_gray_and_color():
    assert to_rgb(np.zeros((10, 10), np.uint8)).shape == (10, 10, 3)
    assert to_rgb(np.zeros((10, 10, 3), np.uint8)).shape == (10, 10, 3)


def test_cache_keyed_by_backbone_and_preprocess():
    a = cache_path("resnet50", "P1", 224, "R0")
    assert a != cache_path("resnet50", "P2", 224, "R0")
    assert a != cache_path("densenet121", "P1", 224, "R0")
    assert a != cache_path("resnet50", "P1", 224, "R1")


def test_f13_concatenates_handcrafted():
    ids = ["a", "b"]
    emb = pd.DataFrame(np.ones((2, 2048)), index=ids, columns=[f"emb_{i}" for i in range(2048)])
    hand = pd.DataFrame({"geo_x": [1.0, 2.0], "tex_y": [3.0, 4.0], "hog_0": [0.0, 1.0]}, index=ids)
    c = combine_features(emb, hand)
    assert c.shape == (2, 2048 + 3) and list(c.index) == ids
