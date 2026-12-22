# Planetary Defense Analytics: Classifying and Predicting Asteroid Properties

## Project Overview

This project uses Machine Learning to analyze asteroid properties and predict potentially hazardous asteroids and their diameters.

It focuses on two tasks:

1. **PHA Classification:** Predict whether an asteroid is Potentially Hazardous (PHA).
2. **Diameter Prediction:** Estimate asteroid diameter using its orbital and physical properties.

## Objectives

- Perform data cleaning and exploratory data analysis.
- Preprocess numerical and categorical features.
- Handle class imbalance using SMOTE.
- Perform feature selection and feature importance analysis.
- Train and compare multiple Machine Learning models.
- Evaluate model performance.
- Build an interactive Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Models

### Classification
- Logistic Regression
- Decision Tree Classifier
- XGBoost Classifier

### Regression
- Linear Regression
- Decision Tree Regressor
- XGBoost Regressor

## Evaluation Metrics

**Classification:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Regression:**
- MAE
- RMSE
- R² Score

## Project Files

- `data_cleaning_and_eda.ipynb`
- `data_exploration.ipynb`
- `feature_engineering_and_ml.ipynb`
- `model_evaluation.ipynb`
- `pha_dataset.csv`
- `app.py`
- `classification_preprocessor.pkl`
- `regression_preprocessor.pkl`
- `xgb_classification_model.json`
- `xgb_regression_model.json`
- `requirements.txt`

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Application Features

- Enter asteroid parameters.
- Predict PHA classification.
- Predict asteroid diameter in kilometres.
- View predictions through an interactive Streamlit interface.

## Project Status

Machine Learning model development and local Streamlit application testing have been completed. Final verification and deployment are in progress.

## Live Streamlit Application

The project is deployed using Streamlit Cloud.

[Click here to open Planetary Defense Analytics App](https://planetary-asteroids-project-gci5c8yrsyxybzev7e4jvn.streamlit.app/)
