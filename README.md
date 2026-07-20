# CODSOFT_TASK1 — Movie Genre Classification

**CodSoft Machine Learning Internship — Task 1**

Predicts a movie's genre from its plot summary using TF-IDF text features and
classic ML classifiers (Naive Bayes, Logistic Regression, Linear SVM).

## Dataset

[Genre Classification Dataset IMDb](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb) (Kaggle)

Download it and extract so the structure looks like:

```
CODSOFT_TASK1/
└── data/
    └── Genre Classification Dataset/
        ├── description.txt
        ├── train_data.txt
        ├── test_data.txt
        └── test_data_solution.txt
```

Each line is formatted as `ID ::: TITLE ::: GENRE ::: DESCRIPTION`
(test_data.txt omits GENRE).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook movie_genre_classification.ipynb
```

## Approach

1. Parse the `:::`-delimited text files into pandas DataFrames.
2. Clean plot summaries (lowercase, strip punctuation/digits, remove stopwords).
3. Vectorize text with TF-IDF (unigrams + bigrams, 50k max features).
4. Train and compare three classifiers: Multinomial Naive Bayes, Logistic
   Regression, and Linear SVM.
5. Evaluate the best model on the held-out `test_data_solution.txt` set.
6. Save the trained model and vectorizer to `models/`.

## Results

See `movie_genre_classification.ipynb` for full metrics, confusion matrix, and
per-genre classification report. Genre imbalance (drama/documentary dominate)
means macro-averaged scores are meaningfully lower than raw accuracy.

## Files

- `movie_genre_classification.ipynb` — full notebook (EDA → training → evaluation)
- `requirements.txt` — Python dependencies
