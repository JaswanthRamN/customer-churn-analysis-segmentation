"""Train a churn classifier and compare it with a class-prior baseline."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from src.generate_data import ROOT, SEED
from src.preprocess import PROCESSED, TARGET, clean_predictors, predictor_preprocessor

TRAIN_CSV = PROCESSED / "train_snapshots.csv"
MODEL_PATH = ROOT / "models/churn_logistic_regression.joblib"
METRICS = ("roc_auc", "average_precision", "balanced_accuracy")


def train_and_compare(train: pd.DataFrame):
    """Compare on training folds, then refit logistic regression on all training rows."""
    predictors = clean_predictors(train)
    target = pd.to_numeric(train[TARGET], errors="coerce")
    if not target.isin([0, 1]).all() or target.value_counts().reindex([0, 1], fill_value=0).min() < 5:
        raise ValueError("Five-fold stratified validation requires at least five rows of each churn class.")
    target = target.astype(int)

    logistic = make_pipeline(predictor_preprocessor(), LogisticRegression(max_iter=1000))
    baseline = make_pipeline(predictor_preprocessor(), DummyClassifier(strategy="prior"))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(predictors, target))
    rows = []
    for name, estimator in (("Logistic regression", logistic), ("Dummy (class prior)", baseline)):
        scores = cross_validate(
            estimator, predictors, target, cv=folds, scoring=METRICS, error_score="raise",
        )
        for metric in METRICS:
            values = scores[f"test_{metric}"]
            rows.append({
                "model": name, "metric": metric, "mean": values.mean(), "std": values.std(),
            })

    return logistic.fit(predictors, target), pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV, help="Prepared training CSV.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    model, comparison = train_and_compare(pd.read_csv(args.train))
    print("Five-fold cross-validation on training records (mean and standard deviation)")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"Saved the fitted pipeline to {args.model}.")


if __name__ == "__main__":
    main()
