"""Select a churn threshold from out-of-fold training probabilities."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, fbeta_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.generate_data import SEED
from src.preprocess import PROCESSED, TARGET, clean_predictors
from src.train_model import FOREST_MODEL_PATH, TRAIN_CSV

THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
MIN_PRECISION = 0.30
LOW_RISK_CUTOFF = 0.15


def training_probabilities(model, train: pd.DataFrame) -> pd.Series:
    target = pd.to_numeric(train[TARGET], errors="coerce")
    if not target.isin([0, 1]).all() or target.value_counts().reindex([0, 1], fill_value=0).min() < 5:
        raise ValueError("Expected at least five training rows of each binary churn class.")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # cross_val_predict clones the pipeline and refits preprocessing inside each fold.
    scores = cross_val_predict(
        model, clean_predictors(train), target.astype(int), cv=folds, method="predict_proba",
    )
    return pd.Series(scores[:, 1], index=train.index, name="churn_probability")


def compare_thresholds(target: pd.Series, probabilities: pd.Series) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        flagged = probabilities.ge(threshold)
        rows.append({
            "threshold": threshold,
            "flagged": int(flagged.sum()),
            "precision": precision_score(target, flagged, zero_division=0),
            "recall": recall_score(target, flagged, zero_division=0),
            "f2": fbeta_score(target, flagged, beta=2, zero_division=0),
        })
    return pd.DataFrame(rows)


def select_threshold(comparison: pd.DataFrame) -> float:
    eligible = comparison.loc[comparison["precision"].ge(MIN_PRECISION)]
    if eligible.empty:
        raise ValueError("No candidate threshold meets the 30% minimum precision.")
    return float(eligible.sort_values(
        ["f2", "precision", "threshold"], ascending=False,
    ).iloc[0]["threshold"])


def risk_bands(probabilities: pd.Series, threshold: float) -> pd.Series:
    return pd.cut(
        probabilities, bins=[0, LOW_RISK_CUTOFF, threshold, float("inf")],
        labels=["Low", "Medium", "High"], right=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV)
    parser.add_argument("--model", type=Path, default=FOREST_MODEL_PATH)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    target = pd.to_numeric(train[TARGET], errors="raise")
    probabilities = training_probabilities(joblib.load(args.model), train)
    comparison = compare_thresholds(target, probabilities)
    threshold = select_threshold(comparison)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Selected threshold: {threshold:.2f}")
    bands = risk_bands(probabilities, threshold)
    print(target.groupby(bands, observed=False).agg(customers="size", churn_rate="mean"))
    comparison.to_csv(PROCESSED / "churn_threshold_comparison.csv", index=False)


if __name__ == "__main__":
    main()
