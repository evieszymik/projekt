import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from data_generator import generate_samples, features, classes

def test_generated_data_size():
    data = generate_samples(500)
    assert len(data) == 500

def test_generated_data_columns():
    data = generate_samples(100)
    for feature in features:
        assert feature in data.columns
    assert "fault" in data.columns

def test_generated_data_classes():
    data = generate_samples(100)
    assert set(data['fault'].unique()).issubset(set(classes.keys()))

def test_generated_data_not_empty():
    data = generate_samples(100)

    assert not data.empty

def test_generator_reproducibility():
    data1 = generate_samples(100, random_state=42)
    data2 = generate_samples(100, random_state=42)

    assert data1.equals(data2)