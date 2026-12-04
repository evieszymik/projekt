import pandas as pd
import numpy as np

features = ["temperature", "pressure", "vibration", "current"]
classes = {0: "brak_awarii", 1: "przeciążenie_elektryczne", 2: "uszkodzenie_łożyska", 3: "wyciek_z_układu_hydraulicznego", 4: "kawitacja_pompy"}

def generate_samples(n, random_state=42):
    data = []
    np.random.seed(random_state)
    for _ in range(n):
        fault = np.random.choice([0, 1, 2, 3, 4], p=[0.4, 0.15, 0.15, 0.15, 0.15])
        # brak awarii
        if fault == 0:
            temperature = np.random.normal(54.0, 6.0)
            pressure = np.random.normal(5.8, 0.6)
            vibration = np.random.normal(2.6, 0.8)
            current = np.random.normal(14.5, 1.8)

        # przeciążenie elektryczne, temperature > 80, current > 19
        elif fault == 1:
            subcase = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
            if subcase == 1:
                temperature = np.random.normal(85.0, 4.5)
                current = np.random.normal(16.0, 1.8)
            elif subcase == 2:
                temperature = np.random.normal(66.0, 6.0)
                current = np.random.normal(21.5, 1.8)
            else:
                temperature = np.random.normal(86.0, 4.5)
                current = np.random.normal(21.5, 1.8)

            vibration = np.random.normal(2.8, 0.8)
            pressure = np.random.normal(5.6, 0.6)

        # uszkodzenie łożyska, vibration > 5.5, temperature > 65
        elif fault == 2:
            temperature = np.random.normal(73.0, 3.8)
            pressure = np.random.normal(5.5, 0.6)
            vibration = np.random.normal(7.1, 1.1)
            current = np.random.normal(15.5, 1.7)

        # wyciek z układu hydraulicznego, vibration < 4.8, pressure < 3
        elif fault == 3:
            temperature = np.random.normal(55.0, 6.0)
            pressure = np.random.normal(2.3, 0.45)
            vibration = np.random.normal(2.5, 0.8)
            current = np.random.normal(14.0, 1.8)

        # kawitacja pompy, vibration > 4.8, pressure < 4.5
        elif fault == 4:
            temperature = np.random.normal(56.0, 4.5)
            pressure = np.random.normal(3.6, 0.55)
            vibration = np.random.normal(6.3, 1.0)
            current = np.random.normal(13.5, 1.8)

        data.append([fault, temperature, pressure, vibration, current])
   
    df = pd.DataFrame(data, columns=["fault"] + features)
    return df
