# Telco Customer Churn Prediction

Predicting which telecom customers are likely to cancel their service, using machine learning.

## Problem
Losing customers is expensive. If a company can spot likely churners early, it can offer them a retention deal. This project builds a model to flag those customers.

## Data
Telco Customer Churn dataset (Kaggle): 7,043 customers, about 26% of whom churned.

**[Live demo: try the app here](https://telco-churn-predict-jr2f6unquhxrcaj2nuw9m5.streamlit.app/)**

## Approach
1. Cleaned the data (fixed `TotalCharges`, which was stored as text)
2. Split into 80% train / 20% test, keeping the churn ratio equal in both
3. Trained a baseline Logistic Regression, then compared Random Forest and Gradient Boosting
4. Improved churn detection using class weights

## Results (churn class, test set)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.62 | 0.55 | 0.59 |
| Random Forest | 0.63 | 0.49 | 0.55 |
| Gradient Boosting | 0.66 | 0.54 | 0.59 |
| **Logistic Regression (balanced)** | 0.49 | **0.79** | **0.61** |

Accuracy alone is misleading here, since always predicting "stays" scores about 73%. Class weights raised recall from 0.55 to 0.79, so the model catches about 79% of churners. The trade-off is more false alarms (precision fell from 0.62 to 0.49). For churn, that is usually acceptable because losing a customer costs more than sending a retention offer.

## Key findings
- **Tenure** is the strongest retention signal: long-time customers rarely leave.
- **Two-year and one-year contracts** greatly reduce churn compared to month-to-month.
- **Fiber optic internet** customers churn more than DSL customers.

## Tools
Python, pandas, scikit-learn, Jupyter/Colab

## How to run
Open `telecom_churn_rate_prediction_.ipynb` in Google Colab, upload the dataset CSV from Kaggle, and run all cells.
