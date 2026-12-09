"""
Heart Disease Prediction
------------------------
Predicts whether a patient has heart disease using the
UCI Cleveland Heart Disease dataset (303 patients, 13 features).

Steps:
1. Load and clean the data
2. Split into train / test sets
3. Train two models: Logistic Regression and Random Forest
4. Compare them and save a few charts to the "images" folder

Run:  python train.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = "data/heart.csv"
IMAGE_DIR = "images"


def load_data(path):
    df = pd.read_csv(path, na_values="?")

    # A few rows have missing values in "ca" and "thal" - just drop them
    df = df.dropna()

    # Original target "num" goes from 0 (no disease) to 4 (severe).
    # We turn it into a simple yes / no question: 0 = healthy, 1 = disease
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    return df


def plot_target_balance(df):
    counts = df["target"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["No disease", "Disease"], counts.values, color=["#4CAF50", "#E53935"])
    plt.title("Patients in the dataset")
    plt.ylabel("Number of patients")
    plt.tight_layout()
    plt.savefig(f"{IMAGE_DIR}/target_balance.png", dpi=100)
    plt.close()


def plot_feature_importance(model, feature_names):
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values()

    plt.figure(figsize=(6, 5))
    importance.plot(kind="barh", color="#1E88E5")
    plt.title("Which features matter most? (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{IMAGE_DIR}/feature_importance.png", dpi=100)
    plt.close()


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)

    df = load_data(DATA_FILE)
    print(f"Loaded {len(df)} patients")
    plot_target_balance(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    # 80% for training, 20% for testing. stratify keeps the same
    # ratio of sick / healthy patients in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        # Logistic Regression works better when features are on the same scale
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    best_name, best_score = None, 0
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = accuracy_score(y_test, predictions)

        print(f"\n=== {name} ===")
        print(f"Accuracy: {score:.2%}")
        print(classification_report(y_test, predictions,
                                    target_names=["No disease", "Disease"]))

        if score > best_score:
            best_name, best_score = name, score

    print(f"Best model: {best_name} ({best_score:.2%})")

    # Confusion matrix of the best model
    best_model = models[best_name]
    ConfusionMatrixDisplay.from_estimator(
        best_model, X_test, y_test,
        display_labels=["No disease", "Disease"], cmap="Blues"
    )
    plt.title(f"Confusion matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(f"{IMAGE_DIR}/confusion_matrix.png", dpi=100)
    plt.close()

    plot_feature_importance(models["Random Forest"], X.columns)
    print(f"\nCharts saved to the '{IMAGE_DIR}' folder")


if __name__ == "__main__":
    main()
