"""Diabetes risk prediction on the Pima Indians Diabetes dataset.

Loads 768 patient records, cleans hidden missing values, trains a
Random Forest classifier and reports accuracy, recall and feature importance.
Educational project, not medical advice.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# In this dataset a 0 in these columns really means "not measured"
ZERO_AS_MISSING = ["plas", "pres", "skin", "insu", "mass"]
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Download the dataset as a DataFrame."""
    return fetch_openml("diabetes", version=1, as_frame=True).frame


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Treat zeros as missing, fill with the column median, encode the label."""
    df = df.copy()
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    print("Missing values found:")
    print(df[ZERO_AS_MISSING].isna().sum(), "\n")
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].fillna(df[ZERO_AS_MISSING].median())
    df["class"] = (df["class"] == "tested_positive").astype(int)
    return df


def train_and_evaluate(df: pd.DataFrame) -> None:
    """Train on 80% of the data and test on the hidden 20%."""
    X = df.drop(columns="class")
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}\n")
    print(classification_report(y_test, predictions))

    importance = pd.Series(model.feature_importances_, index=X.columns)
    print("Feature importance:")
    print(importance.sort_values(ascending=False).round(3))


def main() -> None:
    df = clean_data(load_data())
    train_and_evaluate(df)


if __name__ == "__main__":
    main()
