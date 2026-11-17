import hashlib

import numpy as np
import pandas as pd

from cdt.splits import early_stop_split, inner_folds, iter_folds, make_outer_splits


def _manifest():
    return pd.DataFrame({"image_id": [f"d{i:02d}" for i in range(39)] + [f"s{i:02d}" for i in range(10)],
                         "label": [1] * 39 + [0] * 10})


def test_each_image_tested_once_per_repeat():
    sp = make_outer_splits(_manifest())
    assert len(sp) == 49 * 10
    assert (sp.groupby(["repeat", "image_id"]).size() == 1).all()


def test_every_outer_test_fold_has_two_controls():
    m = _manifest()
    sp = make_outer_splits(m).merge(m, on="image_id")
    counts = sp[sp.label == 0].groupby(["repeat", "fold"]).size()
    assert len(counts) == 50 and (counts == 2).all()


def test_deterministic():
    h = lambda df: hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    assert h(make_outer_splits(_manifest())) == h(make_outer_splits(_manifest()))
    assert h(make_outer_splits(_manifest(), seed=1)) != h(make_outer_splits(_manifest()))


def test_iter_folds_disjoint_and_complete():
    m = _manifest()
    sp = make_outer_splits(m)
    n = 0
    for rep, fold, tr, te in iter_folds(sp, m, repeats=[0]):
        assert not set(tr) & set(te) and len(tr) + len(te) == 49
        n += 1
    assert n == 5


def test_inner_folds_have_both_classes():
    m = _manifest()
    sp = make_outer_splits(m)
    y_all = m.set_index("image_id")["label"]
    for rep, fold, tr, te in iter_folds(sp, m, repeats=range(10)):
        for itr, iva in inner_folds(tr, y_all[tr].to_numpy(), seed=42):
            assert set(y_all[iva]) == {0, 1}
            assert set(y_all[itr]) == {0, 1}


def test_early_stop_split_has_both_classes_and_is_disjoint():
    m = _manifest()
    y_all = m.set_index("image_id")["label"]
    tr = list(m.image_id[:30]) + list(m.image_id[39:47])
    fit, val = early_stop_split(tr, y_all[tr].to_numpy(), seed=42)
    assert not set(fit) & set(val) and set(fit) | set(val) == set(tr)
    assert set(y_all[val]) == {0, 1}


def test_groups_never_split():
    m = _manifest()
    groups = np.arange(49)
    groups[1] = groups[0]  # d00 ve d01 aynı grup
    groups[40] = groups[39]  # s00 ve s01 aynı grup
    sp = make_outer_splits(m, groups=pd.Series(groups, index=m.image_id))
    for rep, g in sp.groupby("repeat"):
        f = g.set_index("image_id")["fold"]
        assert f["d00"] == f["d01"] and f["s00"] == f["s01"]
