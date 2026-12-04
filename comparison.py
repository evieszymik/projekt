import matplotlib.pyplot as plt
import seaborn as sns
from data_generator import classes
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def compare_models(model_results, expert_results):
    X_test = model_results["X_test"]
    Y_test = model_results["Y_test"]
    ml_predictions = model_results["predictions"]

    comparison = X_test.copy()
    comparison["actual"] = Y_test.values
    comparison["expert"] = expert_results
    comparison["ml_prediction"] = ml_predictions

    comparison["agreement"] = comparison["expert"] == comparison["ml_prediction"]

    agreement = comparison["agreement"].mean()

    expert_accuracy = accuracy_score(Y_test, expert_results)
    ml_accuracy = model_results["accuracy"]

    return {"comparison": comparison, "agreement": agreement, "expert_accuracy": expert_accuracy, "ml_accuracy": ml_accuracy}


def show_comparison(results):
    comparison = results["comparison"]
    print(f"Zgodność diagnoz: {results["agreement"] * 100:.2f}%")
    print(f"Dokładność systemu eksperckiego: {results["expert_accuracy"] * 100:.2f}%")
    print(f"Dokładność modelu ML: {results["ml_accuracy"] * 100:.2f}%")

    print("\nPrzykładowe przpadki")
    print(comparison.head(15))

    print("\nRaport systemu eksperckiego")
    print(classification_report(comparison["actual"], comparison["expert"], labels=list(classes.keys()), target_names=list(classes.values()), zero_division=0))
    print("\nRaport modelu ML")
    print(classification_report(comparison["actual"], comparison["ml_prediction"], labels=list(classes.keys()), target_names=list(classes.values()), zero_division=0))


def plot_confusion_matrix(results):
    comparison = results["comparison"]

    matrix = confusion_matrix(comparison["expert"], comparison["ml_prediction"], labels=list(classes.keys()))
    plt.figure(figsize=(10, 7))

    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=list(classes.values()), yticklabels=list(classes.values()))
    plt.title("Zgodność systemu eksperckiego i modelu ML")
    plt.xlabel("Predykcja Modelu ML")
    plt.ylabel("Diagnoza Systemu Eksperckiego")
    plt.tight_layout()
    plt.show()

    matrix = confusion_matrix(comparison["actual"], comparison["ml_prediction"], labels=list(classes.keys()))
    plt.figure(figsize=(10, 7))
    
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=list(classes.values()), yticklabels=list(classes.values()))
    plt.title("Zgodność modelu ML z aktualnymi danymi")
    plt.xlabel("Predykcja Modelu ML")
    plt.ylabel("Aktualna diagnoza")
    plt.tight_layout()
    plt.show()

    matrix = confusion_matrix(comparison["actual"], comparison["expert"], labels=list(classes.keys()))
    plt.figure(figsize=(10, 7))
    
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=list(classes.values()), yticklabels=list(classes.values()))
    plt.title("Zgodność systemu eksperckiego z aktualnymi danymi")
    plt.xlabel("Diagnoza Systemu Eksperckiego")
    plt.ylabel("Aktualna Diagnoza")
    plt.tight_layout()
    plt.show()


def show_final_summary(comparison_results):
    comparison = comparison_results["comparison"]
    disagreements = comparison[comparison["agreement"] == False]

    print("PODSUMOWANIE")
    print(f"LIczba próbek testowych: {len(comparison)}")
    print("Dokładność diagnozy:")
    print(f"System ekspercki: {comparison_results['expert_accuracy'] * 100:.2f}%")
    print(f"Model ML: {comparison_results['ml_accuracy'] * 100:.2f}%")
    print(f"Zgodność systemów: {comparison_results['agreement'] * 100:.2f}%")
    print(f"Liczba rozbieżnych diagnoz: {len(disagreements)}")
    print("Przykładowe rozbieżności:")
    if disagreements.empty:
        print("Brak rozbieżności.")
    else:
        print(disagreements.head(10))
