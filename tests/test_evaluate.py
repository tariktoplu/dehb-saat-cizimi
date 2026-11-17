import json

import numpy as np
import pandas as pd
import pytest

from cdt import evaluate
from cdt.config import Experiment


def _exp(kol="FAKE"):
    return Experiment(id="Z9", kol=kol, rol="kontrol", roi="yok", preprocess="yok", augment="A0",
                      ozellik="yok", model="x", dengesizlik="yok", tekrar=2, kaynak=["test"])


@pytest.fixture
def env(tmp_path, monkeypatch):
    m = pd.DataFrame({"image_id": [f"d{i:02d}" for i in range(39)] + [f"s{i}" for i in range(10)],
                      "label": [1] * 39 + [0] * 10})
    from cdt.splits import make_outer_splits
    sp = make_outer_splits(m, n_repeats=2)
    monkeypatch.setattr(evaluate, "_load_inputs", lambda: (m, sp))
    monkeypatch.setattr(evaluate, "RUNS", tmp_path)
    seen = []

    @evaluate.register_arm("FAKE")
    def fake(exp, train, test_ids, seed):
        seen.append((set(train["image_id"]), list(test_ids), list(train.columns)))
        p = np.where([t.startswith("d") for t in test_ids], 0.8, 0.2)
        st = ["analiz_edilemedi" if t == "d00" else "ok" for t in test_ids]
        return pd.DataFrame({"image_id": test_ids, "y_prob": np.where(np.array(st) == "ok", p, 0.5),
                             "status": st})
    return m, seen


def test_runner_writes_contract(env):
    m, _ = env
    d = evaluate.run_experiment(_exp(), repeats=[0, 1])
    pred = pd.read_csv(d / "predictions.csv")
    assert list(pred.columns) == ["exp_id", "image_id", "repeat", "fold", "y_true", "y_prob", "status"]
    assert (pred.groupby(["repeat", "image_id"]).size() == 1).all() and len(pred) == 98
    y = m.set_index("image_id")["label"]
    assert (pred["y_true"].to_numpy() == y[pred["image_id"]].to_numpy()).all()
    assert (d / "config.snapshot.yaml").exists()


def test_runner_never_passes_test_labels(env):
    _, seen = env
    evaluate.run_experiment(_exp(), repeats=[0])
    for train_ids, test_ids, cols in seen:
        assert not train_ids & set(test_ids)
        assert all(isinstance(t, str) for t in test_ids)
        assert cols == ["image_id", "label"]


def test_unavailable_predictions_counted(env):
    d = evaluate.run_experiment(_exp(), repeats=[0, 1])
    met = json.loads((d / "metrics.json").read_text())
    assert met["n_unavailable"] == 2  # d00, her tekrarda bir
    assert met["auc_mean"] > 0.95
