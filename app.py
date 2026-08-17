import streamlit as st
import pandas as pd
import numpy as np
import joblib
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
    classification_report
)

# Page configuration
st.set_page_config(
    page_title="ML Classification & Evaluation Dashboard",
    page_icon="🔬",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
        .main-header {
            font-size: 32px;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 8px;
        }
        .sub-header {
            font-size: 16px;
            color: #4B5563;
            margin-bottom: 24px;
        }
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">Classification Model Benchmarking Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">M.Tech (AIML/DSE) Machine Learning Assignment 2</div>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.header("Configuration & Controls")

# 1. Dataset Upload Option (CSV)
uploaded_file = st.sidebar.file_uploader("Upload Test Dataset (CSV)", type=["csv"])

# 2. Model Selection Dropdown
model_options = {
    "Logistic Regression": "model/logistic_regression.joblib",
    "Decision Tree": "model/decision_tree.joblib",
    "kNN": "model/knn.joblib",
    "Naive Bayes": "model/naive_bayes.joblib",
    "Random Forest (Ensemble)": "model/random_forest.joblib"
}
selected_model_name = st.sidebar.selectbox("Select ML Model", list(model_options.keys()))

# Model Descriptions
model_descriptions = {
    "Logistic Regression": "Linear classification model utilizing logistic sigmoid function with L2 regularization.",
    "Decision Tree": "Non-linear partitioning model with max depth set to prevent overfitting.",
    "kNN": "Instance-based non-parametric classifier using Euclidean distance metric ($k=5$).",
    "Naive Bayes": "Probabilistic classifier applying Bayes theorem under strong feature independence assumptions.",
    "Random Forest (Ensemble)": "Ensemble bagging method aggregating 100 decision trees to minimize variance."
}

st.sidebar.info(model_descriptions[selected_model_name])

# Load Data
df = None
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Custom test data loaded successfully!")
else:
    try:
        df = pd.read_csv("test_data.csv")
        st.sidebar.info("Using default benchmark test data (`test_data.csv`).")
    except Exception as e:
        st.error("Please upload a valid CSV test dataset.")

if df is not None:
    if 'target' not in df.columns:
        st.error("Error: The test dataset must contain a 'target' column.")
    else:
        X_test = df.drop(columns=['target'])
        y_test = df['target']

        # Load Scaler & Model
        try:
            scaler = joblib.load("model/scaler.joblib")
            model = joblib.load(model_options[selected_model_name])
            
            # Predict
            if selected_model_name in ["Logistic Regression", "kNN"]:
                X_test_transformed = scaler.transform(X_test)
                y_pred = model.predict(X_test_transformed)
                y_prob = model.predict_proba(X_test_transformed)[:, 1] if hasattr(model, "predict_proba") else y_pred
            else:
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            # Calculate Evaluation Metrics
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            mcc = matthews_corrcoef(y_test, y_pred)

            # Display 6 Metrics in 6 Columns
            st.subheader(f"Evaluation Metrics — {selected_model_name}")
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Accuracy", f"{acc:.4f}")
            col2.metric("AUC Score", f"{auc:.4f}")
            col3.metric("Precision", f"{prec:.4f}")
            col4.metric("Recall", f"{rec:.4f}")
            col5.metric("F1 Score", f"{f1:.4f}")
            col6.metric("MCC Score", f"{mcc:.4f}")

            st.divider()

            # Display Visualizations
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.subheader("Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                            xticklabels=['Benign (0)', 'Malignant (1)'],
                            yticklabels=['Benign (0)', 'Malignant (1)'], ax=ax)
                ax.set_xlabel("Predicted Label")
                ax.set_ylabel("True Label")
                st.pyplot(fig)

            with col_right:
                st.subheader("Classification Report")
                report_dict = classification_report(y_test, y_pred, output_dict=True, target_names=['Benign (0)', 'Malignant (1)'])
                report_df = pd.DataFrame(report_dict).transpose()
                st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

            st.divider()

            # Preview Dataset
            with st.expander("Preview Test Dataset"):
                st.dataframe(df.head(10), use_container_width=True)

        except Exception as e:
            st.error(f"Error loading model or evaluating predictions: {e}")