"""Engineer and export pre-observation customer features."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.generate_data import FULL_CSV, ROOT
from src.load_data import DATABASE
from src.preprocess import IDENTIFIER, PROCESSED, clean_predictors

TENURE_BANDS = ["00-05 months", "06-23 months", "24-59 months", "60+ months"]
FEATURE_SQL = ROOT / "sql/04_customer_features.sql"


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    predictors = clean_predictors(frame)
    usage = predictors["monthly_usage"].where(predictors["monthly_usage"].gt(0))
    return predictors.assign(
        tenure_band=pd.cut(predictors["tenure_months"], [0, 6, 24, 60, float("inf")],
                           right=False, labels=TENURE_BANDS).astype("string"),
        spend_per_usage_unit=predictors["monthly_spend"].div(usage),
        contacts_per_10_usage_units=predictors["support_contacts"].mul(10).div(usage),
    )


def feature_table(frame: pd.DataFrame) -> pd.DataFrame:
    return (engineer_features(frame).assign(customer_id=frame[IDENTIFIER])
            .set_index(IDENTIFIER).sort_index().reset_index())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FULL_CSV)
    parser.add_argument("--output", type=Path, default=PROCESSED / "customer_features.csv")
    parser.add_argument("--verify-database", type=Path, nargs="?", const=DATABASE)
    args = parser.parse_args()
    table = feature_table(pd.read_csv(args.input))
    if args.verify_database:
        with closing(sqlite3.connect(args.verify_database)) as connection:
            sql_table = pd.read_sql_query(FEATURE_SQL.read_text(encoding="utf-8"), connection)
        pd.testing.assert_frame_equal(table, sql_table[table.columns], check_dtype=False)
        print("SQL and Python features match.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table):,} customer feature rows to {args.output}.")


if __name__ == "__main__":
    main()
