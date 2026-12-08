class Rule:
    def __init__(self, conditions, fault, certainty, features):
        self.conditions = conditions      # lista faktów wymaganych do aktywacji reguły
        self.fault = fault                # awaria, którą reguła identyfikuje
        self.certainty = certainty        # współczynnik pewności reguły
        self.important_features = features # cechy mające wpływ na wynik

# reguły eksperckie
rules = [
    # przeciążenie elektryczne
    Rule(conditions=lambda x: x["temperature"] > 80 or x["current"] > 19, fault=1, certainty=0.92, features=["temperature", "current"]),

    # uszkodzenie łożyska
    Rule(conditions=lambda x: x["vibration"] > 5.5 and x["temperature"] > 65, fault=2, certainty=0.8, features=["temperature", "vibration"]),

    # wyciek z układu hydraulicznego
    Rule(conditions=lambda x: x["vibration"] < 4.8 and x["pressure"] < 3, fault=3, certainty=0.7, features=["vibration", "pressure"]),

    # kawitacja pompy
    Rule(conditions=lambda x: x["vibration"] > 4.8 and x["pressure"] < 4.5, fault=4, certainty=0.95, features=["vibration", "pressure"]),
]

def get_matching_rules(row):
    matching_rules = []
    for rule in rules:
        if rule.conditions(row):
            matching_rules.append(rule)
    return matching_rules

def expert_system(row):
    matching_rules = get_matching_rules(row)

    if not matching_rules:
        return 0

    best_rule = max(matching_rules, key=lambda r: r.certainty)
    return best_rule.fault
