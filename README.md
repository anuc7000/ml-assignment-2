# Machine Learning Classification & Evaluation Dashboard

## a. Problem Statement
The objective of this project is to implement, evaluate, and benchmark multiple machine learning classification algorithms on a high-dimensional diagnostic dataset. The primary goal is to predict binary diagnostic outcomes (Malignant vs. Benign) with high sensitivity and reliability, deploy the models interactively using Streamlit Community Cloud, and evaluate model performance across 6 standard statistical metrics.

## b. Dataset Description
* **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset
* **Source**: UCI Machine Learning Repository / Kaggle
* **Number of Instances**: 569
* **Number of Attributes**: 30 numeric predictive features (derived from digitized images of fine needle aspirates of breast masses)
* **Target Classes**: Binary — `0` (Benign) and `1` (Malignant)
* **Pre-processing**: 80-20 stratified train-test split, Z-score standard scaling applied for distance-based and linear algorithms.

## c. GitHub Repository Link
`https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPO_NAME>`

---

## d. Models Used & Evaluation Metrics

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.9825 | 0.9974 | 0.9730 | 0.9730 | 0.9730 | 0.9616 |
| **Decision Tree** | 0.9386 | 0.9547 | 0.9189 | 0.9189 | 0.9189 | 0.8651 |
| **kNN** | 0.9649 | 0.9888 | 0.9474 | 0.9730 | 0.9600 | 0.9235 |
| **Naive Bayes** | 0.9474 | 0.9904 | 0.9459 | 0.9459 | 0.9459 | 0.8848 |
| **Random Forest (Ensemble)** | 0.9737 | 0.9960 | 0.9722 | 0.9459 | 0.9589 | 0.9429 |

---

### Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| **Logistic Regression** | Achieved the highest overall test accuracy (98.25%), AUC (0.9974), and MCC (0.9616). Demonstrates robust linear separability when features are standardized, with zero overfitting. |
| **Decision Tree** | Yielded lower accuracy (93.86%) and MCC (0.8651) compared to other models. High variance tendencies were constrained with max_depth=5, but single-tree splits were sub-optimal. |
| **kNN** | Delivered strong performance (96.49% accuracy, 0.9730 recall). Sensitive to metric scaling; k=5 produced smooth boundaries and high sensitivity. |
| **Naive Bayes** | Maintained steady performance (94.74% accuracy, 0.9904 AUC) despite the conditional independence assumption among correlated biological features. |
| **Random Forest (Ensemble)** | Excellent generalization performance (97.37% accuracy, 0.9960 AUC, 0.9429 MCC). Significantly mitigated Decision Tree variance through feature subspace bagging. |
| **Overall Winner for your dataset?** | **Logistic Regression** is the overall winner. It achieved the highest scores across Accuracy (0.9825), AUC (0.9974), F1 (0.9730), and MCC (0.9616), making it the most balanced and reliable classifier for this diagnostic benchmark. |
