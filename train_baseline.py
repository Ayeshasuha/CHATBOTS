"""BASELINE: TF-IDF + Logistic Regression. Saves to model/baseline_tfidf.joblib.

Usage: python train_baseline.py
"""
import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_PATH = "intents.json"
MODEL_PATH = "model/baseline_tfidf.joblib"


def load_dataset(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    X, y = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            X.append(pattern.lower())
            y.append(intent["tag"])
    return X, y


def build_pipeline():
    # Word n-grams capture phrases; char n-grams make it robust to typos.
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=20, max_iter=2000)
    return Pipeline([("features", features), ("clf", clf)])


if __name__ == "__main__":
    X, y = load_dataset()
    print(f"Training on {len(X)} utterances across {len(set(y))} intents")

    pipe = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv)
    print(f"5-fold CV accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

    pipe.fit(X, y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
