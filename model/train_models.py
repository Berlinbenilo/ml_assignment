import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

RANDOM_STATE = 42
DATA_PATH = "data.csv"
MODEL_DIR = "model"

# ---------------------------------------------------------------------------
# 1. Load & clean data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

# Drop the id column and the stray unnamed/empty column that ships with the
# public version of this dataset (all-NaN "Unnamed: 32" column).
drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
drop_cols += [c for c in ["id"] if c in df.columns]
df = df.drop(columns=drop_cols)

# Encode target: Malignant = 1, Benign = 0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

feature_cols = [c for c in df.columns if c != "diagnosis"]
X = df[feature_cols]
y = df["diagnosis"]

print(f"Dataset shape: {df.shape} | Features: {len(feature_cols)} | Instances: {len(df)}")
print(df["diagnosis"].value_counts())

# ---------------------------------------------------------------------------
# 2. Train / test split (stratified, 80/20)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# Save the held-out test split (original units, with true labels) for reuse
# by the Streamlit app and for submission as test_data.csv
test_data = X_test.copy()
test_data["diagnosis"] = y_test.map({1: "M", 0: "B"}).values
test_data.to_csv("test_data.csv", index=False)
print(f"Saved test_data.csv with shape {test_data.shape}")

# ---------------------------------------------------------------------------
# 3. Scale features (fit on train only)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
joblib.dump(feature_cols, f"{MODEL_DIR}/feature_columns.pkl")

# ---------------------------------------------------------------------------
# 4. Define models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}

file_names = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}

# ---------------------------------------------------------------------------
# 5. Train, evaluate, save
# ---------------------------------------------------------------------------
results = []

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    joblib.dump(model, f"{MODEL_DIR}/{file_names[name]}")

    y_pred = model.predict(X_test_scaled)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_prob = y_pred

    metrics = {
        "ML Model Name": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
    }
    results.append(metrics)
    print(metrics)

results_df = pd.DataFrame(results)
results_df.to_csv(f"{MODEL_DIR}/metrics_comparison.csv", index=False)
print("\nSaved model/metrics_comparison.csv")
print(results_df.to_string(index=False))
