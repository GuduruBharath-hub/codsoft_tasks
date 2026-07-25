# CODSOFT_TASK3 — Customer Churn Prediction

**CodSoft Machine Learning Internship — Task 3**

Predicts whether a bank customer will churn using demographic and account
usage features, comparing Logistic Regression, Random Forest, and Gradient
Boosting classifiers.

## Dataset

[Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (Kaggle)

10,000 bank customers with a ~20% churn rate. Download it and place it so
the structure looks like:

```
CODSOFT_TASK3/
└── data/
    └── Churn_Modelling.csv
```

Columns: `RowNumber`, `CustomerId`, `Surname` (identifiers, dropped),
`CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`,
`NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, and the
target `Exited` (1 = churned).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook customer_churn_prediction.ipynb
```

## Approach

1. Load the dataset and check for missing values (none present).
2. Explore churn rate overall and by geography, gender, age, number of
   products, account balance, and active-member status.
3. Drop identifier columns (`RowNumber`, `CustomerId`, `Surname`) that carry
   no predictive signal.
4. Build a `ColumnTransformer` that scales numeric features
   (`CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`,
   `IsActiveMember`, `EstimatedSalary`) and one-hot encodes the low-cardinality
   categoricals `Geography` / `Gender`, wrapped in an `sklearn` `Pipeline` per
   model so preprocessing is fit only on the training split.
5. Train and compare three classifiers — Logistic Regression, Random Forest,
   Gradient Boosting — using `class_weight="balanced"` where supported to
   account for the churn class being the ~20% minority.
6. Evaluate with accuracy, precision, recall, F1, and ROC-AUC (plain accuracy
   alone is misleading given the class imbalance); plot confusion matrices
   and ROC curves for all three models.
7. Inspect Random Forest feature importances.
8. Save the best-performing pipeline (preprocessing + model bundled
   together) to `models/` via `joblib`.

## Results

Gradient Boosting was the best model on the held-out test set (20% split,
stratified): **~87% accuracy, ROC-AUC ~0.87**, with Random Forest close
behind. Logistic Regression trails both — the relationship between features
and churn is non-linear enough that tree ensembles have a clear edge. Age,
number of products, and active-member status are the most predictive
features, ahead of raw account balance. See
`customer_churn_prediction.ipynb` for full metrics, confusion matrices, ROC
curves, and the feature-importance plot.

## Files

- `customer_churn_prediction.ipynb` — full notebook (EDA → preprocessing → training → evaluation)
- `requirements.txt` — Python dependencies
