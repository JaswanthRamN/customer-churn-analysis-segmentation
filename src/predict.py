"""Score an unlabeled customer CSV using the saved churn pipeline."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate_model import FINAL_THRESHOLD, risk_bands
from src.generate_data import ROOT
from src.preprocess import clean_predictors
from src.train_model import FOREST_MODEL_PATH
from src.validate_data import read_records, validate_records

SAMPLE_OUTPUT = ROOT / "reports/churn_risk_scores.csv"


def score_customers(model, records: list[dict]) -> pd.DataFrame:
    if not records:
        raise ValueError("Expected at least one customer snapshot.")
    issues = validate_records(records, require_outcome=False)
    if issues:
        raise ValueError("\n".join(issues))
    snapshots = pd.DataFrame(records)
    churn_column = list(model.classes_).index(1)
    scores = pd.Series(
        model.predict_proba(clean_predictors(snapshots))[:, churn_column],
        index=snapshots.index,
    )
    return snapshots[["customer_id", "observation_date"]].assign(
        churn_probability=scores,
        risk_band=risk_bands(scores, FINAL_THRESHOLD),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV without the churn outcome column.")
    parser.add_argument("--model", type=Path, default=FOREST_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=SAMPLE_OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() in (args.input.resolve(), args.model.resolve()):
        parser.error("Choose an output path different from the input CSV and model.")

    records = read_records(args.input, require_outcome=False)
    predictions = score_customers(joblib.load(args.model), records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Wrote {len(predictions):,} risk predictions to {args.output}.")


if __name__ == "__main__":
    main()
