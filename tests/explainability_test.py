import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from data_generator import generate_samples
from model import train_model
from explainability import (
    explain_model,
    explain_single_prediction
)
import matplotlib
matplotlib.use("Agg")

def test_explain_model_returns_importance():
    data = generate_samples(500)
    result = train_model(data)

    importance = explain_model(result["model"], result["X_test"])

    assert len(importance) == 4
    assert np.all(importance >= 0)


def test_explain_single_prediction():
    data = generate_samples(500)
    result = train_model(data)

    explanation = explain_single_prediction(result["model"], result["X_test"], 10)

    assert "sample" in explanation
    assert "prediction" in explanation
    assert "shap_values" in explanation

    assert len(explanation["shap_values"]) == 4