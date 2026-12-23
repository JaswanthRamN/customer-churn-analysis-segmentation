"""Compare training thresholds or run the final evaluation at the fixed threshold."""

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
FINAL_THRESHOLD = 0.20  # Fixed using Day 18 training data.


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


def evaluate_holdout(model) -> None:
    """Score the reserved split once using the threshold fixed during training."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
        average_precision_score, confusion_matrix, f1_score, roc_auc_score,
    )

    from src.reporting import FIGURES, save_figure

    threshold = FINAL_THRESHOLD
    holdout = pd.read_csv(PROCESSED / "holdout_snapshots.csv")
    target = pd.to_numeric(holdout[TARGET], errors="raise")
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError("Holdout must contain both binary churn classes.")

    scores = model.predict_proba(clean_predictors(holdout))[:, 1]
    flagged = scores >= threshold
    matrix = confusion_matrix(target, flagged, labels=[0, 1])
    metrics = {
        "precision": precision_score(target, flagged, zero_division=0),
        "recall": recall_score(target, flagged, zero_division=0),
        "f1": f1_score(target, flagged, zero_division=0),
        "roc_auc": roc_auc_score(target, scores),
        "average_precision": average_precision_score(target, scores),
    }

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=["Stayed", "Churned"]).plot(
        ax=axes[0], colorbar=False, cmap="Blues",
    )
    axes[0].set_title(f"Confusion matrix | Threshold {threshold:.2f}")
    RocCurveDisplay.from_predictions(target, scores, ax=axes[1], name="Random forest")
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axes[1].legend(loc="lower right")
    axes[1].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(target, scores, ax=axes[2], name="Random forest")
    axes[2].axhline(target.mean(), linestyle="--", color="gray", label="Churn prevalence")
    axes[2].legend(loc="upper right")
    axes[2].set_title("Precision–recall curve")
    figure.suptitle("Final churn evaluation | Reserved synthetic holdout")
    output = save_figure(figure, FIGURES / "churn_holdout_evaluation.png")

    print(f"Holdout rows: {len(target):,}; churned: {int(target.sum()):,}; flagged: {int(flagged.sum()):,}")
    print(f"Threshold: {threshold:.2f}")
    print("Confusion matrix (actual rows, predicted columns; stayed, churned):")
    print(matrix)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(output)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CSV)
    parser.add_argument("--model", type=Path, default=FOREST_MODEL_PATH)
    parser.add_argument("--final-holdout", action="store_true",
                        help="Evaluate the saved forest on the reserved split at the fixed threshold.")
    args = parser.parse_args()
    if args.final_holdout:
        evaluate_holdout(joblib.load(args.model))
        return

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
