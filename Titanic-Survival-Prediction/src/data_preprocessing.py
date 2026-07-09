"""Data loading, cleaning, and preprocessing pipeline."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import DATA_PATH


# ── Load ───────────────────────────────────────────────────────────────────────
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ── Explore ────────────────────────────────────────────────────────────────────
def explore_data(df: pd.DataFrame) -> None:
    print("\n--- First 5 rows ---")
    print(df.head())
    print("\n--- Missing values ---")
    print(df.isnull().sum())
    print("\n--- Data types & non-null counts ---")
    df.info()
    print("\n--- Summary statistics ---")
    print(df.describe())


# ── Preprocess ─────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Clean and transform the raw dataframe.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    df = df.copy()

    # Drop columns that carry no predictive signal after feature engineering
    df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], inplace=True, errors="ignore")

    # Fill missing values (pandas 2.x compatible)
    df["Age"]      = df["Age"].fillna(df["Age"].median())
    df["Fare"]     = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Encode binary categorical
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # One-hot encode Embarked
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    # Ensure boolean dummies are int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Features / target split
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    # Train / test split (80 / 20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardise numerical features
    num_cols = ["Age", "Fare", "SibSp", "Parch"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, scaler
