"""Model utilities for the Smart Crop Recommendation System.

Running `python model.py` reproduces the notebook pipeline (same split, same
settings, same random state), saves the Random Forest to random_forest_model.pkl
and stores the evaluation results in model_metadata.json. The Streamlit app only
LOADS these files; it never retrains.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "Crop_recommendation.csv"
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
META_PATH = BASE_DIR / "model_metadata.json"

# Exact column order used for training in the notebook (x = df.drop(columns=['label']))
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"


def train_and_save():
    """Re-create the notebook pipeline exactly and export model + metrics."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score)
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    df = pd.read_csv(DATA_PATH)
    x, y = df.drop(columns=[TARGET]), df[TARGET]
    assert list(x.columns) == FEATURES, "Dataset columns differ from expected order"

    # Notebook: 75/25 stratified split, random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=42)

    # KNN: scaled features, k chosen by 5-fold CV over k=1..10 (notebook cells 8-16)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    cv = [cross_val_score(KNeighborsClassifier(n_neighbors=k), Xtr_s, y_train, cv=5).mean()
          for k in range(1, 11)]
    best_k = int(np.argmax(cv)) + 1
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(Xtr_s, y_train)

    # Decision Tree and Random Forest on original feature values (no scaling)
    dt = DecisionTreeClassifier(criterion="gini", max_depth=15, random_state=42).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

    preds = {"KNN": knn.predict(Xte_s),
             "Decision Tree": dt.predict(X_test),
             "Random Forest": rf.predict(X_test)}
    results = []
    for name, p in preds.items():
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p, average="macro", zero_division=0),
            "Recall": recall_score(y_test, p, average="macro", zero_division=0),
            "F1-score": f1_score(y_test, p, average="macro", zero_division=0),
        })

    best = max(results, key=lambda r: r["Accuracy"])["Model"]
    correct = int((y_test.to_numpy() == preds["Random Forest"]).sum())

    joblib.dump(rf, MODEL_PATH)
    meta = {
        "features": FEATURES,
        "classes": [str(c) for c in rf.classes_],
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "knn_best_k": best_k,
        "best_model": best,
        "rf_correct": correct,
        "rf_incorrect": int(len(y_test)) - correct,
        "feature_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        "feature_importance": dict(zip(FEATURES, map(float, rf.feature_importances_))),
        "results": results,
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    return rf, meta


def load_model():
    return joblib.load(MODEL_PATH)


def load_metadata():
    return json.loads(META_PATH.read_text())


def predict_crop(model, values):
    """values: dict {feature: float}. Returns (crop, top3 list of (crop, score))."""
    row = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    crop = str(model.predict(row)[0])
    proba = model.predict_proba(row)[0]
    top = np.argsort(proba)[::-1][:3]
    return crop, [(str(model.classes_[i]), float(proba[i])) for i in top]


if __name__ == "__main__":
    rf, meta = train_and_save()
    print("Saved", MODEL_PATH.name, "and", META_PATH.name)
    for r in meta["results"]:
        print(f'{r["Model"]:14s} acc={r["Accuracy"]:.4f} prec={r["Precision"]:.4f} '
              f'rec={r["Recall"]:.4f} f1={r["F1-score"]:.4f}')
    print("KNN k =", meta["knn_best_k"], "| best =", meta["best_model"])
