import shap
import numpy as np
import matplotlib.pyplot as plt
from expert_system import expert_system, get_matching_rules
from data_generator import classes, features
import pandas as pd

def explain_model(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    values = shap_values.values
    
    importance = np.abs(values).mean(axis=(0, 2))

    feature_importance = (importance)
    feature_names = X_test.columns

    print("Liczba cech:", len(X_test.columns))
    print("Nazwy cech:", list(X_test.columns))

    plt.figure(figsize=(8, 5))
    plt.barh(feature_names, feature_importance)
    plt.title("Globalne znaczenie cech – SHAP")
    plt.xlabel("Średnia wartość bezwzględna SHAP")
    plt.ylabel("Czujnik")
    plt.tight_layout()
    plt.show()
    return feature_importance


def explain_single_prediction(model, X_test, index):
    explainer = shap.TreeExplainer(model)
    sample = X_test.iloc[[index]]

    prediction = model.predict(sample)[0]

    shap_values = explainer(sample)
    values = shap_values.values

    class_index = list(model.classes_).index(prediction)
    single_values = values[0, :, class_index]

    shap_importance = pd.Series(single_values, index=features)

    shap_importance = shap_importance.reindex(shap_importance.sort_values(ascending=False).index)
    
    plt.figure(figsize=(8, 5))

    plt.barh(X_test.columns, single_values)

    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Wpływ SHAP na wynik klasy")
    plt.ylabel("Czujnik")

    plt.title(f"Wyjaśnienie pojedynczej diagnozy - klasa {prediction}")

    plt.tight_layout()
    plt.show()

    print("Pomiary czujników:")
    print(sample)

    print(f"\nPrzewidziana klasa awarii: {prediction} - {classes[prediction]}")
    print("Wpływ cech:")
    print(shap_importance)
    return {"sample": sample, "prediction": prediction, "shap_values": shap_importance}


def compare_single_explanation(explanation, X_test, index):
    sample = X_test.iloc[[index]]
    ml_prediction = explanation["prediction"]

    expert_prediction = expert_system(sample.iloc[0])
    matching_rules = get_matching_rules(sample.iloc[0])

    print("\nPorównanie diagnoz")
    print("Zgodność diagnoz:", ml_prediction == expert_prediction)
    print("Diagnoza ML:", classes[ml_prediction])
    print("Wpływ cech:")
    print(explanation["shap_values"].nlargest(2))
    print("Diagnoza ekspercka:", classes[expert_prediction])
    
    if not matching_rules:
        print("Brak pasujących reguł")

    print("Wszystkie pasujące reguły eksperckie:")
    for rule in matching_rules:
        print(f"Awaria: {classes[rule.fault]}, certainty: {rule.certainty}, czynniki: {rule.important_features}")
