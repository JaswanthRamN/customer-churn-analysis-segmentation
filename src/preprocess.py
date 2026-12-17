"""Clean pre-observation predictors and produce a stratified holdout."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.generate_data import FULL_CSV, PLANS, ROOT, SEED
from src.validate_data import RANGES

IDENTIFIER = "customer_id"
TARGET = "churn_30d"
NUMERIC = ("tenure_months", "monthly_spend", "monthly_usage", "support_contacts")
PREDICTORS = (*NUMERIC, "plan")
PROCESSED = ROOT / "data/processed"


def clean_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.loc[:, list(PREDICTORS)].copy()
    for column in NUMERIC:
        _, maximum = RANGES[column]
        values = pd.to_numeric(clean[column], errors="coerce").astype(float)
        valid = values.between(0, maximum)
        if RANGES[column][0] is int:
            valid &= values.mod(1).eq(0)
        clean[column] = values.where(valid)
    plans = clean["plan"].astype("string").str.strip().str.title()
    clean["plan"] = plans.where(plans.isin(PLANS), "Unknown")
    return clean


def split_snapshots(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    identifiers = frame[IDENTIFIER]
    if not identifiers.astype("string").str.fullmatch(r"C[0-9]{6}", na=False).all():
        raise ValueError("Customer IDs must be valid synthetic identifiers.")
    if identifiers.duplicated().any():
        raise ValueError("Expected one observation per customer.")
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError("Expected both binary churn classes for stratification.")
    clean = clean_predictors(frame).assign(
        customer_id=identifiers, observation_date=frame["observation_date"],
        churn_30d=target.astype(int),
    )
    train, holdout = train_test_split(
        clean, test_size=0.25, random_state=SEED, stratify=clean[TARGET],
    )
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def predictor_preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    return ColumnTransformer([
        ("numeric", numeric, list(NUMERIC)),
        ("plan", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["plan"]),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FULL_CSV)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    train, holdout = split_snapshots(pd.read_csv(args.input))
    preprocessor = predictor_preprocessor().fit(train.loc[:, list(PREDICTORS)])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("holdout", holdout)):
        matrix = preprocessor.transform(frame.loc[:, list(PREDICTORS)])
        frame.to_csv(args.output_dir / f"{name}_snapshots.csv", index=False)
        print(f"{name}: {len(frame)} snapshots, {matrix.shape[1]} transformed columns, "
              f"{frame[TARGET].mean():.1%} observed churn.")


if __name__ == "__main__":
    main()
