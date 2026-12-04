# Wsparcie diagnostyki awarii technicznych: baza reguł serwisowych vs klasyfikator na danych z czujników z wyjaśnialnością
# System wskazuje najbardziej prawdopodobną przyczynę awarii urządzenia, porównując bazę reguł serwisowych (zapisaną wiedzę technika)
# z klasyfikatorem ML trenowanym na historycznych danych z czujników i wcześniej zdiagnozowanych usterkach. 
# Należy zaimplementować obie ścieżki oraz moduł wyjaśnialności (SHAP/LIME) wskazujący, które odczyty czujników 
# najbardziej wpłynęły na predykcję modelu ML. 
# Analizie podlega zgodność wskazań obu podejść dla tych samych przypadków testowych oraz to,
# czy cechy wskazywane przez model ML pokrywają się z warunkami zawartymi w regułach eksperckich. 
# Celem jest pokazanie, czy podejście oparte na danych "odkrywa" tę samą wiedzę, którą technik zakodował ręcznie w regułach.

from data_generator import generate_samples, classes
from expert_system import expert_system
from model import train_model
from comparison import compare_models, show_comparison, plot_confusion_matrix, show_final_summary
from explainability import explain_model, explain_single_prediction, compare_single_explanation

# generowanie danych
data = generate_samples(2000)

print(data.head())
print("Liczba przypadków:")
print(data["fault"].value_counts().sort_index())

ml_model = train_model(data)

test_data = ml_model["X_test"]
expert_predictions = test_data.apply(lambda x: expert_system(x), axis=1)
print(test_data.head())

comparison = compare_models(ml_model, expert_predictions)
show_comparison(comparison)
plot_confusion_matrix(comparison)

explain_model(ml_model["model"], test_data)
explanation = explain_single_prediction(ml_model["model"], test_data, 30)
compare_single_explanation(explanation, test_data, 30)

show_final_summary(comparison)
