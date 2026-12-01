# Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to leave, with a small Flask web app for making predictions.

## Problem
Keeping a customer is cheaper than winning a new one. This project predicts which customers are likely to churn so a company could contact them early.

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle: 7,043 customers and 21 columns. About 26.5% of customers churned, so the classes are imbalanced.

## What I did
1. **Cleaning:** TotalCharges was loaded as text because of 11 blank values. All 11 customers had tenure 0 (new customers), so the blanks were filled with 0.
2. **Exploration:** Month-to-month contracts had a 42.7% churn rate versus 2.8% for two-year contracts. About 58% of customers in their first 2 months churned.
3. **Preparation:** Dropped customerID, one-hot encoded the text columns (30 input columns), and made a stratified 80/20 train/test split.
4. **Modeling:** Compared Logistic Regression (scaled features) and Random Forest, both with class_weight="balanced".
5. **Model choice:** Logistic Regression, because the goal is to catch customers who leave.

## Results (test set, 1,409 customers)
| Model | Recall (churn) | Precision (churn) | Accuracy | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.79 | 0.51 | 0.74 | 0.84 |
| Random Forest | 0.50 | 0.63 | 0.79 | 0.82 |

Logistic Regression catches 79% of customers who leave, at the cost of some false alarms. Accuracy alone is misleading here, because always predicting "stay" would score about 73.5%.

## Web app
A Flask form takes a customer's details and returns the chance of churn.

![High risk customer](Images/customer1_high_risk.png)
![Low risk customer](Images/customer2_low_risk.png)

## Run it
```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000

## Files
- `churn-model.ipynb`: analysis and model training
- `app.py`: Flask app
- `templates/index.html`: the form
- `churn_model.pkl`, `scaler.pkl`, `model_columns.pkl`: saved model, scaler and column order

## Limitations
- The form asks for 10 details. Fields it doesn't ask for default to the baseline category.
- TotalCharges is estimated as tenure × monthly charges.
- Trained on one public dataset, so this is a learning project, not a production system.

## Tools
Python, Pandas, scikit-learn, Matplotlib, Seaborn, Flask, joblib