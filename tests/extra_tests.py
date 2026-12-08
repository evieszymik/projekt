import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pytest
from expert_system import expert_system

BASE = {"temperature": 50, "pressure": 5, "vibration": 2, "current": 10}


def sample(**kw):
    s = dict(BASE)
    s.update(kw)
    return s


# --- testy wartosci brzegowych (kazdy prog reguly: tuz nad i tuz pod) ---
@pytest.mark.parametrize("kw, expected", [
    (dict(temperature=80.01), 1), (dict(temperature=79.99), 0),
    (dict(current=19.01), 1), (dict(current=18.99), 0),
    (dict(vibration=5.51, temperature=65.01), 2), (dict(vibration=5.49, temperature=65.01), 0),
    (dict(vibration=5.51, temperature=64.99), 0),
    (dict(vibration=4.79, pressure=2.99), 3), (dict(vibration=4.79, pressure=3.01), 0),
    (dict(vibration=4.81, pressure=4.49), 4), (dict(vibration=4.79, pressure=4.49), 0),
    (dict(vibration=4.81, pressure=4.51), 0),
])
def test_thresholds(kw, expected):
    assert expert_system(sample(**kw)) == expected


# --- testy rozstrzygania konfliktow (priorytet = wspolczynnik pewnosci) ---
@pytest.mark.parametrize("kw, expected", [
    (dict(temperature=90, pressure=4, vibration=7), 4),   # R1, R2, R4 -> R4 (0.95)
    (dict(temperature=90, pressure=4, vibration=5), 4),   # R1, R4 -> R4
    (dict(temperature=90, pressure=2, vibration=4), 1),   # R1, R3 -> R1 (0.92)
    (dict(temperature=90, pressure=5, vibration=7), 1),   # R1, R2 -> R1
    (dict(temperature=70, pressure=4, vibration=7), 4),   # R2, R4 -> R4
])
def test_conflict_resolution(kw, expected):
    assert expert_system(sample(**kw)) == expected


# --- testy spojnikow logicznych (or / and) ---
@pytest.mark.parametrize("kw, expected", [
    (dict(temperature=90), 1), (dict(current=25), 1),
    (dict(vibration=7), 0), (dict(temperature=70), 0),
    (dict(vibration=4, pressure=5), 0), (dict(vibration=2, pressure=2), 3),
    (dict(vibration=6, pressure=5), 0), (dict(vibration=2, pressure=4), 0),
])
def test_logical_connectives(kw, expected):
    assert expert_system(sample(**kw)) == expected


# --- wartosci dokladnie rowne progom (nierownosci sa ostre) ---
@pytest.mark.parametrize("kw", [
    dict(temperature=80), dict(current=19),
    dict(vibration=5.5, temperature=70), dict(vibration=6, temperature=65),
    dict(vibration=4.8, pressure=2.9), dict(vibration=4.7, pressure=3),
    dict(vibration=4.8, pressure=4), dict(vibration=4.9, pressure=4.5),
])
def test_exact_threshold_values_do_not_fire(kw):
    assert expert_system(sample(**kw)) == 0