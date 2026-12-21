"""Compare churn classifiers and fit the selected churn pipeline."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from src.generate_data import ROOT, SEED
from src.preprocess import PROCESSED, TARGET, clean_predictors, predictor_preprocessor

TRAIN_CSV = PROCESSED / "train_snapshots.csv"
MODEL_PATH = ROOT / "models/churn_logistic_regression.joblib"
FOREST_MODEL_PATH = ROOT / "models/churn_random_forest.joblib"
METRICS = ("roc_auc", "average_precision", "balanced_accuracy")


def train_and_compare(train: pd.DataFrame, *, include_forest: bool = False):
    """Compare on training folds, then refit the selected model on all training rows."""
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
    estimators = [("Logistic regression", logistic), ("Dummy (class prior)", baseline)]
    metrics = {name: name for name in METRICS}
    selected = logistic
    if include_forest:
        forest = make_pipeline(
            predictor_preprocessor(),
            RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=10, random_state=SEED),
        )
        estimators.append(("Random forest", forest))
        selected = forest
        metrics.update({
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": "recall",
            "f1": "f1",
        })

    for name, estimator in estimators:
        scores = cross_validate(
            estimator, predictors, target, cv=folds, scoring=metrics, error_score="raise",
        )
        for metric in metrics:
            values = scores[f"test_{metric}"]
            rows.append({
                "model": name, "metric": metric, "mean": values.mean(), "std": values.std(),
            })

    return selected.fit(predictors, target), pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV, help="Prepared training CSV.")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--baseline-only", action="store_true", help="Run the logistic-versus-dummy comparison.")
    args = parser.parse_args()
    model_path = args.model or (MODEL_PATH if args.baseline_only else FOREST_MODEL_PATH)
    model, comparison = train_and_compare(pd.read_csv(args.train), include_forest=not args.baseline_only)
    print("Five-fold cross-validation on training records (mean and standard deviation)")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved the fitted pipeline to {model_path}.")


if __name__ == "__main__":
    main()
