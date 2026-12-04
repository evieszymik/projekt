import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from expert_system import expert_system, get_matching_rules

def test_no_fault():
    sample = {"temperature": 50, "pressure": 5, "vibration": 2, "current": 10}
    assert expert_system(sample) == 0

def test_electrical_overload():
    sample = {"temperature": 90, "pressure": 5, "vibration": 2, "current": 10}
    assert expert_system(sample) == 1

def test_bearing_damage():
    sample = {"temperature": 66, "pressure": 5, "vibration": 6, "current": 10}
    assert expert_system(sample) == 2

def test_hydraulic_leak():
    sample = {"temperature": 50, "pressure": 2, "vibration": 4.5, "current": 10}
    assert expert_system(sample) == 3

def test_pump_failure():
    sample = {"temperature": 50, "pressure": 4, "vibration": 5, "current": 10}
    assert expert_system(sample) == 4

def test_matching_rules_0():
    sample = {"temperature": 50, "pressure": 5, "vibration": 2, "current": 10}
    assert len(get_matching_rules(sample)) == 0

def test_matching_rules_2():
    sample = {"temperature": 90, "pressure": 5, "vibration": 7, "current": 10}
    assert len(get_matching_rules(sample)) == 2

def test_matching_rules_3():
    sample = {"temperature": 90, "pressure": 4, "vibration": 7, "current": 10}
    assert len(get_matching_rules(sample)) == 3