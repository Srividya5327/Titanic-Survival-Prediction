"""Train multiple classifiers, evaluate, and save the best model."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Windows compatibility
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

from data_preprocessing import load_data, explore_data, preprocess
from utils import save_model, set_plot_style, MODEL_PATH


MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 CalibratedClassifierCV(SVC(random_state=42)),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
}


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k:<12}: {v}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))
    return metrics


def plot_confusion_matrix(model, name, X_test, y_test):
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Did Not Survive", "Survived"],
                yticklabels=["Did Not Survive", "Survived"], ax=ax)
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "models", "confusion_matrix.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved -> {out}")


def main():
    set_plot_style()

    df = load_data()
    explore_data(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    results = []
    trained = {}

    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        trained[name] = model
        metrics = evaluate(name, model, X_test, y_test)
        results.append(metrics)

    summary = pd.DataFrame(results).set_index("Model").sort_values("F1", ascending=False)
    print("\n\n== Model Comparison ==")
    print(summary.to_string())

    best_name  = summary["F1"].idxmax()
    best_model = trained[best_name]
    print(f"\nBest model: {best_name}  (F1 = {summary.loc[best_name, 'F1']})")

    plot_confusion_matrix(best_model, best_name, X_test, y_test)
    save_model({"model": best_model, "scaler": scaler, "model_name": best_name})


if __name__ == "__main__":
    main()
