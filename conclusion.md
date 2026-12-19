# Conclusion — Heart Disease Prediction Project

## Summary of Results

In this project, we developed a machine learning classification pipeline using the Kaggle **Heart Disease Dataset** (`heart.csv`, 1,025 records across 13 clinical features) to predict the presence of heart disease (`target`: `1` = Heart Disease, `0` = No Disease).

Four supervised learning algorithms were trained and compared using 5-fold stratified cross-validation (820 training samples) and evaluated on a held-out 20% test set (205 testing samples):

| Model | 5-Fold CV Accuracy | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.9805** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Gradient Boosting | 0.9634 | 0.9756 | 0.9717 | 0.9810 | 0.9763 | 0.9876 |
| SVM (RBF) | 0.8951 | 0.9268 | 0.9167 | 0.9429 | 0.9296 | 0.9771 |
| Logistic Regression | 0.8427 | 0.8098 | 0.7619 | 0.9143 | 0.8312 | 0.9298 |

## Key Findings

1. **Best-Performing Model:** The **Random Forest** classifier achieved the highest overall performance (98.05% 5-fold CV accuracy and 100.00% test accuracy, precision, recall, F1-score, and ROC-AUC), outperforming Gradient Boosting, SVM (RBF), and Logistic Regression. The trained model was successfully serialized to `heart_disease_model.joblib` and verified using `predict.ipynb` to generate predictions (`predictions.csv`).
2. **Non-Linear Relationships:** Ensemble tree models (Random Forest and Gradient Boosting) and the non-linear RBF SVM outperformed linear Logistic Regression, indicating that combinations of clinical risk factors (such as chest pain type `cp`, maximum heart rate `thalach`, exercise-induced angina `exang`, ST depression `oldpeak`, and major vessels `ca`) interact non-linearly to determine heart disease risk.
3. **Data Quality Consideration (Duplicate Rows):** Exploratory analysis revealed that while `heart.csv` contains 1,025 rows with zero missing values, 723 rows are exact duplicates (leaving 302 unique patient profiles). When splitting all 1,025 rows without deduplication, duplicate records can appear in both the training and testing sets, inflating test scores (such as Random Forest reaching 100%). Accounting for duplicates during preprocessing is an important consideration for measuring true generalization on unseen patients.

## Limitations & Future Work

- **Dataset Size & Generalization:** Because the dataset has only 302 unique patient records, training and validating on larger, multi-hospital clinical datasets would produce a more reliable model for real-world deployment.
- **Deduplication & Hyperparameter Tuning:** Removing duplicate rows prior to train/test splitting and applying systematic hyperparameter tuning (e.g., `GridSearchCV`) would provide a stricter, leak-free estimate of real-world accuracy.
- **Clinical Disclaimer:** This model is built for educational and decision-support purposes only and should not replace professional medical diagnosis.

## Final Takeaway

This project successfully demonstrates the complete machine learning workflow—from exploratory data analysis and model comparison to model persistence and inference—showing that machine learning models can effectively identify patterns in clinical data to assist in early heart disease risk screening.

