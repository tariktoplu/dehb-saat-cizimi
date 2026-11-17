"""Deney koşucusu: bir deney kimliği için dış fold'larda kolu çalıştırır, fold dışı tahminleri kaydeder.

Kol sözleşmesi (ArmFn): (exp, train, test_ids, seed) -> DataFrame[image_id, y_prob, status]
  train: yalnızca eğitim kısmının image_id ve label sütunları. Test etiketleri kola verilmez.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import yaml

from cdt.config import ROOT, Experiment, get_experiment, load_yaml
from cdt.metrics import bootstrap_ci, compute_metrics, wilson_ci
from cdt.splits import iter_folds

RUNS = ROOT / "runs"
ARMS: dict[str, Callable] = {}
PRIMARY = ["auc", "bal_acc", "mcc"]


def register_arm(kol: str):
    def deco(fn):
        ARMS[kol] = fn
        return fn
    return deco


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """CDT_SUBSET=session=20220103 ortam değişkeniyle yalnızca o oturumun görüntüleri kullanılır
    (duyarlılık analizi); bölmeler o alt küme için aynı tohumla yeniden üretilir."""
    import os

    from cdt.data import load_manifest
    from cdt.splits import make_outer_splits
    cfg = load_yaml("configs/data.yaml")
    m = load_manifest()
    sub = os.environ.get("CDT_SUBSET")
    if sub:
        key, val = sub.split("=", 1)
        m = m[m[key].astype(str) == val].reset_index(drop=True)
        ev = load_yaml("configs/eval.yaml")
        k = min(ev["n_splits"], int(m.label.value_counts().min()))
        return m, make_outer_splits(m, k, ev["n_repeats"], ev["seed"])
    return m, pd.read_csv(ROOT / cfg["splits"])


def _import_arms() -> None:
    import importlib
    for mod in ("cdt.models_classic", "cdt.features_deep", "cdt.yolo_arms", "cdt.models_finetune",
                "cdt.ensemble"):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name != mod:
                raise


def default_repeats(exp: Experiment) -> list[int]:
    ev = load_yaml("configs/eval.yaml")
    return list(range(ev["n_repeats"])) if exp.tekrar >= ev["n_repeats"] else list(ev["deep_repeats"])


def summarize_repeats(pred: pd.DataFrame, threshold: float = 0.5) -> dict:
    per = []
    for rep, g in pred.groupby("repeat"):
        per.append({"repeat": int(rep), **compute_metrics(g["y_true"], g["y_prob"], threshold)})
    per = pd.DataFrame(per)
    out = {"n_repeats": int(len(per)), "per_repeat": per.to_dict("records")}
    for c in per.columns.drop("repeat"):
        out[f"{c}_mean"] = float(per[c].mean())
        out[f"{c}_sd"] = float(per[c].std(ddof=1)) if len(per) > 1 else 0.0
    return out


def mean_prob_per_image(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.groupby("image_id").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean")).reset_index()


def run_experiment(exp: Experiment | str, repeats: Iterable[int] | None = None, tag: str | None = None,
                   overrides: dict | None = None) -> Path:
    if isinstance(exp, str):
        exp = get_experiment(exp)
    if overrides:
        exp = dataclasses.replace(exp, **overrides)
    if exp.kol not in ARMS:
        _import_arms()
    arm = ARMS[exp.kol]
    manifest, splits = _load_inputs()
    repeats = list(repeats) if repeats is not None else default_repeats(exp)
    ev = load_yaml("configs/eval.yaml") if (ROOT / "configs/eval.yaml").exists() else {"seed": 42}
    labels = manifest.set_index("image_id")["label"]
    name = tag or exp.id
    out = RUNS / f"{dt.date.today():%Y%m%d}_{name}_splits_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows, fallbacks = [], []
    for rep, fold, tr, te in iter_folds(splits, manifest, repeats):
        train = pd.DataFrame({"image_id": tr, "label": labels[tr].to_numpy()})
        res = arm(exp, train, list(te), int(ev["seed"]) + 1000 * rep + fold)
        fallbacks.append(bool(res.attrs.get("batch_fallback", False)))
        res = res.set_index("image_id").loc[te].reset_index()
        rows.append(pd.DataFrame({"exp_id": name, "image_id": te, "repeat": rep, "fold": fold,
                                  "y_true": labels[te].to_numpy(), "y_prob": res["y_prob"].to_numpy(),
                                  "status": res["status"].to_numpy()}))
    pred = pd.concat(rows, ignore_index=True)
    return finalize_run(pred, exp, repeats, overrides, out, any(fallbacks))


def finalize_run(pred: pd.DataFrame, exp: Experiment, repeats: list[int], overrides: dict | None, out: Path,
                 batch_fallback: bool = False) -> Path:
    ev = load_yaml("configs/eval.yaml") if (ROOT / "configs/eval.yaml").exists() else {}
    out.mkdir(parents=True, exist_ok=True)
    pred = pred.copy()
    pred.loc[pred.status != "ok", "y_prob"] = 0.5
    pred.to_csv(out / "predictions.csv", index=False)
    (out / "config.snapshot.yaml").write_text(yaml.safe_dump(
        {"experiment": dataclasses.asdict(exp), "repeats": list(repeats), "overrides": overrides or {},
         "batch_fallback": bool(batch_fallback)}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    met = summarize_repeats(pred)
    met["n_unavailable"] = int((pred.status != "ok").sum())
    agg = mean_prob_per_image(pred)
    met["auc_ci95"] = bootstrap_ci(agg.y_true, agg.y_prob, "auc", n_boot=ev.get("n_boot", 2000))
    cm = compute_metrics(agg.y_true, agg.y_prob)
    met["specificity_wilson95"] = wilson_ci(cm["tn"], cm["tn"] + cm["fp"])
    met["sensitivity_wilson95"] = wilson_ci(cm["tp"], cm["tp"] + cm["fn"])
    (out / "metrics.json").write_text(json.dumps(met, indent=2, ensure_ascii=False, default=float))
    return out


def summary_table(run_dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        snap = yaml.safe_load((d / "config.snapshot.yaml").read_text())["experiment"]
        row = {"run": d.name, "exp_id": snap["id"], "kol": snap["kol"], "rol": snap["rol"],
               "tekrar": m["n_repeats"], "n_unavailable": m.get("n_unavailable", 0)}
        for k in PRIMARY + ["sensitivity", "specificity", "precision", "accuracy", "f1_dehb", "brier"]:
            row[k] = m[f"{k}_mean"]
            row[f"{k}_sd"] = m[f"{k}_sd"]
        row["auc_ci95_lo"], row["auc_ci95_hi"] = m["auc_ci95"]
        row["spec_wilson_lo"], row["spec_wilson_hi"] = m["specificity_wilson95"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["kol", "exp_id"]) if rows else pd.DataFrame()
