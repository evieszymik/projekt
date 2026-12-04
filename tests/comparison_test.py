import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from comparison import compare_models, show_comparison, plot_confusion_matrix, show_final_summary
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

def get_test_data():

    X_test = pd.DataFrame({
        "temperature": [50, 90, 70, 50, 60],
        "pressure": [5, 5, 5, 2, 4],
        "vibration": [2, 2, 6, 4, 6],
        "current": [10, 20, 10, 10, 10]
    })

    Y_test = pd.Series([0, 1, 2, 3, 4])
    predictions = np.array([0, 1, 2, 4, 4])

    model_results = {"X_test": X_test, "Y_test": Y_test, "predictions": predictions, "accuracy": 0.8}
    expert_results = [0, 1, 2, 3, 0]

    return model_results, expert_results


def test_compare_models_returns_dictionary():
    model_results, expert_results = get_test_data()

    result = compare_models(model_results, expert_results)

    assert isinstance(result, dict)
    assert "comparison" in result
    assert "agreement" in result
    assert "expert_accuracy" in result
    assert "ml_accuracy" in result


def test_comparison_has_correct_columns():
    model_results, expert_results = get_test_data()
    result = compare_models(model_results, expert_results)
    comparison = result["comparison"]
    expected_columns = ["temperature", "pressure", "vibration", "current", "actual", "expert", "ml_prediction", "agreement"]

    assert list(comparison.columns) == expected_columns


def test_agreement_calculation():
    model_results, expert_results = get_test_data()
    result = compare_models(model_results, expert_results)

    assert result["agreement"] == 0.6


def test_expert_accuracy():
    model_results, expert_results = get_test_data()
    result = compare_models(model_results, expert_results)

    assert result["expert_accuracy"] == 0.8


def test_ml_accuracy():
    model_results, expert_results = get_test_data()
    result = compare_models(model_results, expert_results)

    assert result["ml_accuracy"] == 0.8


def test_agreement_column():
    model_results, expert_results = get_test_data()
    result = compare_models(model_results, expert_results)
    expected = [True, True, True, False, False]

    assert result["comparison"]["agreement"].tolist() == expected


def test_show_final_summary_without_disagreements(capsys):
    model_results, expert_results = get_test_data()

    # Ustawiamy diagnozy eksperta tak samo jak predykcje ML
    expert_results = model_results["predictions"].tolist()

    result = compare_models(model_results, expert_results)

    show_final_summary(result)

    output = capsys.readouterr().out

    assert "Brak rozbieżności." in output

