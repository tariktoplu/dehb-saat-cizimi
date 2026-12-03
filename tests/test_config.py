from cdt.config import load_experiments, get_experiment

EXPECTED_IDS = {
    "K0", "K1", "K1s", "K2", "K3",
    *[f"H{i}" for i in range(1, 16)],
    *[f"F{i}" for i in range(1, 34)],
    "T1", "T2", "T3", "T4",
    "Y0", "Y1a", "Y1b", "Y2", "Y3", "Y4", "Y5",
    "E1", "E2", "E3", "E4", "E5", "E6", "E7",
}


def test_every_experiment_has_source():
    for e in load_experiments():
        assert e.kaynak, e.id


def test_ids_unique_and_cover_spec():
    ids = [e.id for e in load_experiments()]
    assert len(ids) == len(set(ids))
    assert set(ids) == EXPECTED_IDS


def test_primary_arms():
    assert {e.id for e in load_experiments() if e.rol == "ana"} == {"H1", "F1", "Y2"}


def test_no_flip_outside_y1a():
    flips = [e.id for e in load_experiments() if e.augment == "ultralytics_varsayilan"]
    assert flips == ["Y1a"]


def test_fields_in_allowed_sets():
    for e in load_experiments():
        assert e.roi in {"R0", "R1", "R2", "yok"}, e.id
        assert e.preprocess in {"P0", "P1", "P2", "P3", "P4", "yok"}, e.id
        assert e.augment in {"A0", "A1", "A2", "A3", "A4", "A5", "A6", "ultralytics_varsayilan", "ultralytics_guvenli"}, e.id
        assert e.durum in {"planlandi", "calisti", "iptal"}, e.id
        assert e.tekrar in (3, 10), e.id


def test_get_experiment():
    assert get_experiment("H1").model == "lr"
