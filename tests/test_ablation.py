import json

import numpy as np
import pandas as pd
import pytest
import yaml

from cdt.ensemble import comparison_table, ensemble_predictions, mask_clock
from tests.synthetic import make_clock, make_page


def test_mask_clock_removes_all_ink_inside_box():
    page, box = make_page(make_clock(300), clutter=True, seed=1)
    out = mask_clock(page, box)
    H, W = page.shape[:2]
    x0, y0 = int((box[0] - box[2] / 2) * W), int((box[1] - box[3] / 2) * H)
    x1, y1 = int((box[0] + box[2] / 2) * W), int((box[1] + box[3] / 2) * H)
    assert out[y0:y1, x0:x1].min() > 200
    assert out.shape == page.shape and (out[:y0 - 5] == page[:y0 - 5]).all()


def _run(tmp_path, name, probs, repeats=(0, 1)):
    d = tmp_path / f"20260101_{name}_splits_v1"
    d.mkdir()
    rows = []
    ids = [f"d{i}" for i in range(8)] + [f"s{i}" for i in range(4)]
    for r in repeats:
        for k, i in enumerate(ids):
            rows.append({"exp_id": name, "image_id": i, "repeat": r, "fold": 0, "y_true": int(i[0] == "d"),
                         "y_prob": probs[k], "status": "ok"})
    pd.DataFrame(rows).to_csv(d / "predictions.csv", index=False)
    return d


def test_ensemble_uses_common_repeats_only(tmp_path):
    a = _run(tmp_path, "A", np.linspace(0.2, 0.9, 12), repeats=(0, 1, 2))
    b = _run(tmp_path, "B", np.linspace(0.9, 0.2, 12), repeats=(0, 1))
    e = ensemble_predictions([a, b])
    assert set(e["repeat"]) == {0, 1}
    assert np.allclose(e["y_prob"], 0.55)


def test_comparison_table_is_antisymmetric(tmp_path):
    rng = np.random.default_rng(0)
    a = _run(tmp_path, "A", rng.random(12))
    b = _run(tmp_path, "B", rng.random(12))
    ab = comparison_table(a, [b], n_boot=200).iloc[0]
    ba = comparison_table(b, [a], n_boot=200).iloc[0]
    assert ab["delta_auc"] == pytest.approx(-ba["delta_auc"])


def test_variant_changes_only_one_field():
    from cdt.config import get_experiment
    import dataclasses
    e = get_experiment("H1")
    v = dataclasses.replace(e, roi="R1")
    diff = {f.name for f in dataclasses.fields(e) if getattr(e, f.name) != getattr(v, f.name)}
    assert diff == {"roi"}
