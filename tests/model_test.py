import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from model import train_model
from data_generator import generate_samples

def test_model_training():
    data = generate_samples(500)
    model = train_model(data)

    assert "model" in model
    assert model["model"] is not None

def test_model_prediction():
    data = generate_samples(500)
    result = train_model(data)
    model = result["model"]
    predictions = model.predict(result["X_test"])

    assert len(predictions) == len(result["X_test"])
    assert np.array_equal(predictions, result["predictions"])

def test_model_predicts_valid_classes():
    data = generate_samples(500)
    result = train_model(data)
    model = result["model"]
    predictions = model.predict(result["X_test"])

    assert set(predictions).issubset(set(data["fault"].unique()))


def test_model_accuracy_range():
    data = generate_samples(500)
    result = train_model(data)

    assert 0 <= result["accuracy"] <= 1

