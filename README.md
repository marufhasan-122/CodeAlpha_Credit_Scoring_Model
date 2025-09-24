# Credit Scoring ML Project

This project predicts whether a person is creditworthy based on financial and demographic features using machine learning. The project includes data preprocessing, feature engineering, model training, evaluation, and feature importance analysis.

## Dataset
- Original dataset: `data.csv` (12,000 rows, 14 columns)
- Feature-engineered dataset: `data_featured.csv`
- Target column: `Creditworthiness` (0 = Not creditworthy, 1 = Creditworthy)

## Features
**Numeric Features:**
- Age, Income, Debt, Credit_Score, Loan_Amount, Loan_Term, Num_Credit_Cards, Debt_to_Income_Ratio, Loan_to_Income_Ratio, Credit_Utilization, Score_x_History, DTI_x_History

**Categorical Features:**
- Gender, Education, Payment_History, Employment_Status, Residence_Type, Marital_Status, Risk_Bucket

## Preprocessing
- Numeric features scaled using StandardScaler
- Categorical features encoded using One-Hot Encoding
- Pipeline saved as `credit_preprocessing_pipeline.pkl`
- Missing values handled via mean imputation

## Models
- Random Forest Classifier (class_weight='balanced')
- Logistic Regression (class_weight='balanced')
- Hyperparameter tuning using GridSearchCV

## Evaluation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC
- Confusion matrix and ROC curve saved as PNG
- Best model saved as `best_credit_model_balanced.pkl`

## Feature Importance
- Random Forest: `feature_importances_`
- Logistic Regression: coefficients magnitude
