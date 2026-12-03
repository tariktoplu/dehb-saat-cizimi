import numpy as np
import pandas as pd
import pytest

from cdt.augment import augment_n, augmented_feature_rows, copies_per_class, get_augmenter, tta_views
from tests.synthetic import make_clock


def _marker():
    img = np.full((300, 300, 3), 255, np.uint8)
    img[60:90, 200:230] = 0  # sağ üst çeyrekte tek işaret
    return img


def _ink(img):
    g = img if img.ndim == 2 else img.mean(axis=2)
    return g < 100


def test_a0_is_identity():
    img = make_clock(300)
    assert np.array_equal(get_augmenter("A0", 0)(img), img)


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A4", "A5", "A6"])
def test_no_flip_or_large_rotation(name):
    for i, out in enumerate(augment_n(_marker(), name, 200, seed=1)):
        ys, xs = np.nonzero(_ink(out))
        assert len(xs) > 0, i
        assert xs.mean() > 150 and ys.mean() < 150, i


@pytest.mark.parametrize("name", ["A1", "A2", "A4", "A5", "A6"])
def test_clock_stays_in_frame(name):
    img = make_clock(300)
    base = _ink(img).sum()
    for out in augment_n(img, name, 100, seed=2):
        if name == "A1":  # yalnız geometrik: en küçük ölçekte bile mürekkep korunur
            assert _ink(out).sum() >= 0.9 * base * 0.85 ** 2
        border = np.concatenate([_ink(out)[0], _ink(out)[-1], _ink(out)[:, 0], _ink(out)[:, -1]])
        assert border.mean() < 0.05


def test_seeded():
    img = make_clock(300)
    a = augment_n(img, "A3", 5, seed=9)
    b = augment_n(img, "A3", 5, seed=9)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], a[1])


def test_tta_views_count_and_identity_center():
    img = make_clock(300)
    v = tta_views(img)
    assert len(v) == 5 and np.array_equal(v[2], img)


def test_copies_per_class():
    assert copies_per_class(1) == 4 and copies_per_class(0) == 16


def test_augmented_copies_only_from_train_ids():
    train = pd.DataFrame({"image_id": ["a", "b", "c"], "label": [1, 0, 1]})
    loader = lambda iid: make_clock(200, seed=ord(iid))
    feat = lambda crop: {"f": float(crop.mean())}
    X, y = augmented_feature_rows(train, "A1", "R0", seed=0, crop_loader=loader, feat_fn=feat, cache=None)
    srcs = {i.split("#")[0] for i in X.index}
    assert srcs <= {"a", "b", "c"}
    assert len(X) == 4 + 16 + 4 and list(y) == [1] * 4 + [0] * 16 + [1] * 4
