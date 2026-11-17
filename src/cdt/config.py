"""YAML yapılandırma ve deney kataloğu yükleme."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def load_yaml(path: Path | str) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class Experiment:
    id: str
    kol: str
    rol: str
    roi: str
    preprocess: str
    augment: str
    ozellik: str
    model: str
    dengesizlik: str
    tekrar: int
    kaynak: list[str] = field(default_factory=list)
    durum: str = "planlandi"
    notlar: str = ""


def load_experiments(path: Path | str = CONFIGS / "experiments.yaml") -> list[Experiment]:
    return [Experiment(**{k: (str(v) if k not in ("tekrar", "kaynak") else v) for k, v in d.items()})
            for d in load_yaml(path)["deneyler"]]


def get_experiment(exp_id: str) -> Experiment:
    for e in load_experiments():
        if e.id == exp_id:
            return e
    raise KeyError(exp_id)
