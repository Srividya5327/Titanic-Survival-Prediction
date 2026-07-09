"""Utility functions shared across the project."""

import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(ROOT_DIR, "data", "titanic.csv")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "titanic_model.pkl")


# ── Model persistence ──────────────────────────────────────────────────────────
def save_model(model, path: str = MODEL_PATH) -> None:
    """Persist a trained model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved -> {path}")


def load_model(path: str = MODEL_PATH):
    """Load a persisted model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Run train_model.py first.")
    return joblib.load(path)


# ── Plotting helpers ───────────────────────────────────────────────────────────
def save_or_show(fig, filename: str = None) -> None:
    """Show a figure, or save it if a filename is provided."""
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        fig.savefig(filename, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["figure.figsize"] = (8, 5)
