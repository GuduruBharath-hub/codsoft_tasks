# CODSOFT_TASK2 — Credit Card Fraud Detection

**CodSoft Machine Learning Internship — Task 2**

Detects fraudulent credit card transactions using Logistic Regression,
Decision Tree, and Random Forest classifiers on engineered transaction
features, with class-weighted training to handle the severe imbalance
between legitimate and fraudulent transactions.

## Dataset

[Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Kaggle, by kartik2112)

Simulated credit card transactions with cardholder and merchant details.
Download it and extract so the structure looks like:

```
CODSOFT_TASK2/
└── data/
    ├── fraudTrain.csv
    └── fraudTest.csv
```

- `fraudTrain.csv` — 1,296,675 transactions
- `fraudTest.csv` — 555,719 transactions
- Both pre-split by the dataset author; fraud is ~0.5% of rows in each
- Columns include `trans_date_trans_time`, `cc_num`, `merchant`, `category`,
  `amt`, cardholder demographics (`first`, `last`, `gender`, address,
  `dob`, `job`), `lat`/`long` (cardholder) and `merch_lat`/`merch_long`
  (merchant), and the target `is_fraud`

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook credit_card_fraud_detection.ipynb
```

## Approach

1. Load the pre-split `fraudTrain.csv` / `fraudTest.csv` files.
2. Explore class imbalance, fraud rate by merchant category, fraud rate by
   hour of day, and transaction amount by class.
3. Engineer numeric features from the raw columns instead of using
   identifiers directly:
   - `hour`, `day_of_week`, `month` parsed from `trans_date_trans_time`
   - `age` — cardholder age at transaction time, from `dob`
   - `distance_km` — haversine distance between cardholder location and
     merchant location
   - `category`, `gender` kept as low-cardinality categoricals (one-hot
     encoded); `amt`, `city_pop` kept as scaled numeric features
   - High-cardinality/identifying columns (card number, name, address, job,
     merchant name, transaction ID) are dropped
4. Build a `ColumnTransformer` (scaling + one-hot encoding) inside an
   `sklearn` `Pipeline` per model, fit on `X_train` and applied identically
   to `X_test`.
5. Train and compare three classifiers — Logistic Regression, Decision Tree,
   Random Forest — each with `class_weight="balanced"` to handle the
   imbalance. (SMOTE oversampling was considered but is impractical at this
   scale: synthesizing minority samples across a 1.28M-row majority class is
   slow and memory-heavy; class weighting scales cleanly instead.)
6. Evaluate with precision, recall, F1-score, ROC-AUC, and PR-AUC (average
   precision) on the fraud class — plain accuracy is meaningless here since
   predicting "not fraud" for everything already scores >99.5%.
7. Inspect Random Forest feature importances.
8. Save the best-performing pipeline (preprocessing + model bundled
   together) to `models/` via `joblib`.

## Results

See `credit_card_fraud_detection.ipynb` for full metrics, confusion
matrices, ROC curves, and the feature importance plot. Engineered features
— especially cardholder-to-merchant distance and transaction hour — carry
most of the predictive signal, well beyond the raw transaction amount alone.

## Files

- `credit_card_fraud_detection.ipynb` — full notebook (EDA → feature engineering → training → evaluation)
- `requirements.txt` — Python dependencies

## Note

Random Forest training runs on the full ~1.3M-row training set — this cell
can take a few minutes to execute; Logistic Regression and Decision Tree are
much faster.
