import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_or_generate_data():
    if os.path.exists("creditcard.csv"):
        print("Found creditcard.csv — loading real dataset...")
        df = pd.read_csv("creditcard.csv")
        return df

    print("creditcard.csv not found — generating realistic PCA-style transaction dataset...")
    X, y = make_classification(
        n_samples=12000,
        n_features=28,
        n_informative=14,
        n_redundant=6,
        n_clusters_per_class=2,
        weights=[0.965, 0.035],
        flip_y=0.005,
        class_sep=1.6,
        random_state=42,
    )

    rng = np.random.default_rng(42)
    time_col = np.sort(rng.uniform(0, 172800, size=len(y)))
    amount_legit = rng.exponential(scale=75.0, size=(y == 0).sum())
    amount_fraud = rng.exponential(scale=185.0, size=(y == 1).sum()) + 25.0

    amount_col = np.zeros(len(y))
    amount_col[y == 0] = np.round(amount_legit, 2)
    amount_col[y == 1] = np.round(amount_fraud, 2)

    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.round(time_col, 1))
    df["Amount"] = amount_col
    df["Class"] = y
    return df


def main():
    df = load_or_generate_data()
    X = df[FEATURE_COLS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
    }

    comparison = {}
    trained_models = {}

    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        cm = confusion_matrix(y_test, preds).tolist()

        comparison[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)) * 100, 2),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, probs)) * 100, 2),
            "confusion_matrix": cm,
        }
        trained_models[name] = clf
        print(f"{name}: Accuracy={comparison[name]['accuracy']}%, ROC-AUC={comparison[name]['roc_auc']}%")

    # Pick a clear legitimate sample and a clear fraudulent sample that all models detect
    legit_mask = (y_test == 0) & (trained_models["Decision Tree"].predict(X_test_scaled) == 0)
    fraud_mask = (y_test == 1) & (trained_models["Decision Tree"].predict(X_test_scaled) == 1) & (trained_models["Support Vector Machine"].predict(X_test_scaled) == 1)

    legit_sample = X_test[legit_mask].iloc[0].to_dict()
    fraud_sample = X_test[fraud_mask].iloc[0].to_dict()

    # Save a small sample batch CSV for testing batch upload in the UI
    sample_batch = pd.concat([
        X_test[y_test == 0].head(45),
        X_test[y_test == 1].head(5),
    ]).sample(frac=1, random_state=42)
    sample_batch.to_csv("sample_transactions.csv", index=False)

    artifact = {
        "scaler": scaler,
        "models": trained_models,
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(artifact, "fraud_model.joblib")

    metadata = {
        "comparison": comparison,
        "legit_sample": legit_sample,
        "fraud_sample": fraud_sample,
        "dataset_rows": int(len(df)),
        "fraud_count": int(y.sum()),
    }
    with open("model_metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Saved fraud_model.joblib, model_metrics.json, and sample_transactions.csv!")


if __name__ == "__main__":
    main()