import os
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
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
    matthews_corrcoef
)

def run_training_pipeline():
    # 1. Create model directory
    os.makedirs('model', exist_ok=True)

    # 2. Load dataset (UCI Breast Cancer Wisconsin Diagnostic)
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    X = df.drop(columns=['target'])
    y = df['target']

    # 3. Train-Test Split (80-20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, 'model/scaler.joblib')

    # 5. Save test_data.csv for Streamlit upload and testing
    test_df = X_test.copy()
    test_df['target'] = y_test.values
    test_df.to_csv('test_data.csv', index=False)
    print("[✓] test_data.csv exported successfully.")

    # 6. Initialize Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    model_filenames = {
        "Logistic Regression": "model/logistic_regression.joblib",
        "Decision Tree": "model/decision_tree.joblib",
        "kNN": "model/knn.joblib",
        "Naive Bayes": "model/naive_bayes.joblib",
        "Random Forest (Ensemble)": "model/random_forest.joblib"
    }

    results = []

    # 7. Train, Evaluate and Save Models
    for name, clf in models.items():
        # Fit model
        if name in ["Logistic Regression", "kNN"]:
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            y_prob = clf.predict_proba(X_test_scaled)[:, 1]
        else:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)

        # Save model
        joblib.dump(clf, model_filenames[name])

        results.append({
            "ML Model Name": name,
            "Accuracy": round(acc, 4),
            "AUC": round(auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "MCC": round(mcc, 4)
        })

    results_df = pd.DataFrame(results)
    print("\n--- MODEL EVALUATION METRICS TABLE ---")
    print(results_df.to_markdown(index=False))

if __name__ == "__main__":
    run_training_pipeline()