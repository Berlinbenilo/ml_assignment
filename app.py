import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

st.set_page_config(page_title="Breast Cancer Classifier", layout="wide")

MODEL_DIR = "model"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")
    models = {name: joblib.load(f"{MODEL_DIR}/{fname}") for name, fname in MODEL_FILES.items()}
    return scaler, feature_cols, models


@st.cache_data
def load_comparison_table():
    try:
        return pd.read_csv(f"{MODEL_DIR}/metrics_comparison.csv")
    except FileNotFoundError:
        return None


scaler, feature_cols, models = load_artifacts()
comparison_df = load_comparison_table()

st.title("🩺 Breast Cancer Diagnosis — Classification Model Demo")
st.markdown(
    "This app demonstrates **5 classification models** trained on the "
    "[Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) "
    "dataset: Logistic Regression, Decision Tree, kNN, Naive Bayes and Random Forest (ensemble)."
)

# ---------------------------------------------------------------------------
# Sidebar — data upload + model choice
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload test data (CSV)",
    type=["csv"],
    help=(
        "Upload a CSV with the same 30 feature columns used in training, "
        "plus an optional 'diagnosis' column (M/B) with the true labels. "
        "If you don't upload anything, the bundled test_data.csv is used."
    ),
)

model_choice = st.sidebar.selectbox(
    "Choose a model",
    options=list(models.keys()) + ["Compare all models"],
)

run_button = st.sidebar.button("Run Prediction", type="primary")

# ---------------------------------------------------------------------------
# Load test data: uploaded file takes priority, else bundled test_data.csv
# ---------------------------------------------------------------------------
if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)
    data_source = "your uploaded file"
else:
    test_df = pd.read_csv("test_data.csv")
    data_source = "the bundled test_data.csv"

st.subheader("📄 Test Data Preview")
st.caption(f"Showing data from {data_source} — {test_df.shape[0]} rows, {test_df.shape[1]} columns")
st.dataframe(test_df.head(10), use_container_width=True)

has_labels = "diagnosis" in test_df.columns

# Prepare features
drop_cols = [c for c in test_df.columns if c.lower().startswith("unnamed") or c == "id"]
X_input = test_df.drop(columns=drop_cols + (["diagnosis"] if has_labels else []), errors="ignore")

missing_cols = [c for c in feature_cols if c not in X_input.columns]
if missing_cols:
    st.error(
        f"Uploaded CSV is missing required feature columns: {missing_cols}. "
        "Please upload a CSV with the same 30 feature columns used in training."
    )
    st.stop()

X_input = X_input[feature_cols]

y_true = None
if has_labels:
    y_true = test_df["diagnosis"].map({"M": 1, "B": 0})
    if y_true.isna().any():
        # already numeric 0/1
        y_true = test_df["diagnosis"]


def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def evaluate(model, X_scaled, y_true):
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else y_pred
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    return y_pred, y_prob, metrics


status_placeholder = st.empty()

with st.spinner(f"Running prediction — {model_choice}..."):
    X_scaled = scaler.transform(X_input)

    if model_choice == "Compare all models":
        st.subheader("📊 Model Comparison on Uploaded Test Data")
        progress = st.progress(0, text="Starting...")
        rows = []
        preds_by_model = {}
        for i, (name, model) in enumerate(models.items(), start=1):
            progress.progress(i / len(models), text=f"Evaluating {name} ({i}/{len(models)})...")
            y_pred = model.predict(X_scaled)
            preds_by_model[name] = y_pred
            if has_labels and y_true is not None:
                _, _, metrics = evaluate(model, X_scaled, y_true)
                rows.append({"ML Model Name": name, **{k: round(v, 4) for k, v in metrics.items()}})
        progress.empty()

        if rows:
            results_df = pd.DataFrame(rows)
            st.dataframe(results_df, use_container_width=True)
            best_row = results_df.loc[results_df["F1"].idxmax()]
            st.success(f"🏆 Best model by F1 score on this data: **{best_row['ML Model Name']}** (F1 = {best_row['F1']})")
        else:
            st.info(
                "Uploaded data has no 'diagnosis' column with true labels, so evaluation metrics "
                "can't be computed. Showing raw predictions per model instead."
            )
            preds_df = pd.DataFrame(preds_by_model)
            preds_df = preds_df.replace({1: "M", 0: "B"})
            st.dataframe(preds_df, use_container_width=True)

        compare_download_df = test_df.copy()
        for name, preds in preds_by_model.items():
            compare_download_df[f"Predicted_{name}"] = np.where(preds == 1, "M", "B")
        st.download_button(
            "⬇️ Download predictions (CSV)",
            data=df_to_csv_bytes(compare_download_df),
            file_name="predictions_compare_all_models.csv",
            mime="text/csv",
            key="download_compare_all",
        )

        st.subheader("📈 Pre-computed Comparison (from training/validation split)")
        if comparison_df is not None:
            st.dataframe(comparison_df, use_container_width=True)

    else:
        model = models[model_choice]
        y_pred = model.predict(X_scaled)
        y_prob = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else None

        st.subheader(f"🔍 Results — {model_choice}")

        if has_labels and y_true is not None:
            _, _, metrics = evaluate(model, X_scaled, y_true)

            cols = st.columns(6)
            metric_labels = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
            for c, label in zip(cols, metric_labels):
                c.metric(label, f"{metrics[label]:.4f}")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Confusion Matrix**")
                cm = confusion_matrix(y_true, y_pred)
                fig, ax = plt.subplots(figsize=(4, 3.5))
                sns.heatmap(
                    cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Benign", "Malignant"],
                    yticklabels=["Benign", "Malignant"], ax=ax,
                )
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)

            with col2:
                st.markdown("**Classification Report**")
                report = classification_report(
                    y_true, y_pred, target_names=["Benign", "Malignant"], output_dict=True
                )
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
        else:
            st.info(
                "Uploaded data has no 'diagnosis' column with true labels, so evaluation "
                "metrics and confusion matrix can't be computed. Showing predictions only."
            )
            preds_display = test_df.copy()
            preds_display["Predicted Diagnosis"] = np.where(y_pred == 1, "M", "B")
            if y_prob is not None:
                preds_display["Malignant Probability"] = np.round(y_prob, 4)
            st.dataframe(preds_display, use_container_width=True)

        single_download_df = test_df.copy()
        single_download_df["Predicted Diagnosis"] = np.where(y_pred == 1, "M", "B")
        if y_prob is not None:
            single_download_df["Malignant Probability"] = np.round(y_prob, 4)
        st.download_button(
            "⬇️ Download predictions (CSV)",
            data=df_to_csv_bytes(single_download_df),
            file_name=f"predictions_{model_choice.replace(' ', '_').replace('(', '').replace(')', '')}.csv",
            mime="text/csv",
            key="download_single_model",
        )

status_placeholder.success(f"✅ Prediction complete — {model_choice} on {test_df.shape[0]} rows.")
if run_button:
    st.toast("Prediction finished!", icon="✅")

# ---------------------------------------------------------------------------
# Always-visible: full comparison table across all 5 models
# ---------------------------------------------------------------------------
st.divider()
st.subheader("📋 All-Model Comparison Table (held-out validation split)")
if comparison_df is not None:
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.warning("metrics_comparison.csv not found in model/ — run model/train_models.py first.")
