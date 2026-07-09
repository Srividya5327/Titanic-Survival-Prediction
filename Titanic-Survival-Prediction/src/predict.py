"""Interactive prediction script - loads the saved model and predicts survival."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from utils import load_model


def get_input(prompt, cast, valid=None):
    """Prompt the user until a valid value is entered."""
    while True:
        try:
            value = cast(input(prompt).strip())
            if valid and value not in valid:
                print(f"  Please enter one of: {valid}")
                continue
            return value
        except ValueError:
            print("  Invalid input, please try again.")


def build_passenger_df(pclass, sex, age, sibsp, parch, fare, embarked):
    """Assemble a single-row DataFrame matching the training feature schema."""
    row = {
        "Pclass":     pclass,
        "Sex":        1 if sex.lower() == "female" else 0,
        "Age":        age,
        "SibSp":      sibsp,
        "Parch":      parch,
        "Fare":       fare,
        "Embarked_Q": 1 if embarked.upper() == "Q" else 0,
        "Embarked_S": 1 if embarked.upper() == "S" else 0,
    }
    return pd.DataFrame([row])


def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked):
    """Load model and return prediction + probability."""
    bundle = load_model()
    model, scaler, model_name = bundle["model"], bundle["scaler"], bundle["model_name"]

    df = build_passenger_df(pclass, sex, age, sibsp, parch, fare, embarked)

    num_cols = ["Age", "Fare", "SibSp", "Parch"]
    df[num_cols] = scaler.transform(df[num_cols])

    prediction  = model.predict(df)[0]
    probability = model.predict_proba(df)[0][prediction]

    return {
        "survived":   bool(prediction),
        "label":      "Survived" if prediction == 1 else "Did Not Survive",
        "confidence": round(float(probability) * 100, 2),
        "model_used": model_name,
    }


def main():
    print("=" * 50)
    print("   Titanic Survival Predictor")
    print("=" * 50)

    pclass   = get_input("Passenger Class (1 / 2 / 3): ",        int,   valid=[1, 2, 3])
    sex      = get_input("Sex (male / female): ",                 str,   valid=["male", "female"])
    age      = get_input("Age (e.g. 29): ",                       float)
    sibsp    = get_input("Siblings/Spouses aboard (0-8): ",       int)
    parch    = get_input("Parents/Children aboard (0-6): ",       int)
    fare     = get_input("Fare paid (e.g. 32.5): ",               float)
    embarked = get_input("Port of Embarkation (C / Q / S): ",     str,   valid=["C", "Q", "S"])

    result = predict_survival(pclass, sex, age, sibsp, parch, fare, embarked)

    print("\n" + "-" * 50)
    print(f"  Prediction  : {result['label']}")
    print(f"  Confidence  : {result['confidence']}%")
    print(f"  Model used  : {result['model_used']}")
    print("-" * 50)


if __name__ == "__main__":
    main()
