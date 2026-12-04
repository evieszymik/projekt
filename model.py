from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_model(data):
    
    X = data[["temperature", "pressure", "vibration", "current"]]
    Y = data["fault"]

    # podzial na zbiór treningowy i testowy
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42, stratify=Y)

    # trenowanie modelu
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, Y_train)

    # predykcje dla zbiory testowego
    model_predictions = model.predict(X_test)

    # ocena dokładności modelu
    accuracy = accuracy_score(Y_test, model_predictions)

    report = classification_report(Y_test, model_predictions, zero_division=0)

    matrix = confusion_matrix(Y_test, model_predictions, labels=model.classes_)

    return {"model": model, "X_train": X_train, "Y_train": Y_train, "X_test": X_test, "Y_test": Y_test, "predictions": model_predictions, "accuracy": accuracy, "report": report, "confusion_matrix": matrix}
