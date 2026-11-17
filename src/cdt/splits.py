"""Tekrarlı tabakalı dış bölmeler, iç bölmeler ve erken durdurma ayrımı."""
from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split


def make_outer_splits(manifest: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, seed: int = 42,
                      groups: pd.Series | None = None) -> pd.DataFrame:
    ids = manifest["image_id"].to_numpy()
    y = manifest["label"].to_numpy()
    rows = []
    for rep in range(n_repeats):
        rs = seed + rep
        if groups is None:
            it = StratifiedKFold(n_splits, shuffle=True, random_state=rs).split(ids, y)
        else:
            g = groups.loc[ids].to_numpy()
            it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=rs).split(ids, y, g)
        for fold, (_, te) in enumerate(it):
            rows += [{"image_id": ids[i], "repeat": rep, "fold": fold} for i in te]
    return pd.DataFrame(rows).sort_values(["repeat", "fold", "image_id"]).reset_index(drop=True)


def iter_folds(splits: pd.DataFrame, manifest: pd.DataFrame,
               repeats: Iterable[int]) -> Iterator[tuple[int, int, list[str], list[str]]]:
    all_ids = list(manifest["image_id"])
    for rep in repeats:
        s = splits[splits["repeat"] == rep]
        for fold in sorted(s["fold"].unique()):
            test = set(s.loc[s["fold"] == fold, "image_id"])
            yield rep, int(fold), [i for i in all_ids if i not in test], [i for i in all_ids if i in test]


def inner_folds(train_ids: list[str], y: np.ndarray, n_splits: int = 4,
                seed: int = 42) -> list[tuple[list[str], list[str]]]:
    ids = np.asarray(train_ids)
    k = min(n_splits, int(np.bincount(y).min()))
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return [(list(ids[a]), list(ids[b])) for a, b in skf.split(ids, y)]


def early_stop_split(train_ids: list[str], y: np.ndarray, val_frac: float = 0.2,
                     seed: int = 42) -> tuple[list[str], list[str]]:
    fit, val = train_test_split(list(train_ids), test_size=val_frac, stratify=y, random_state=seed)
    return list(fit), list(val)
