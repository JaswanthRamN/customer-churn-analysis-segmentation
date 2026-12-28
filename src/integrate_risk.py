"""Join customer segments with estimated churn risk and summarize spending."""

import sqlite3
from contextlib import closing

import joblib
import pandas as pd

from src.generate_data import FULL_CSV, ROOT
from src.predict import score_customers
from src.preprocess import PROCESSED, TARGET
from src.segmentation import SEGMENT_EXPORT
from src.train_model import FOREST_MODEL_PATH
from src.validate_data import read_records

SUMMARY_SQL = ROOT / "sql/06_segment_risk_summary.sql"


def join_segment_risk(segments: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    for frame in (segments, scores):
        if frame.empty or frame["customer_id"].isna().any():
            raise ValueError("Both inputs must have customer rows with non-null IDs.")
    joined = segments.merge(
        scores.rename(columns={"churn_probability": "estimated_churn_probability"}),
        on="customer_id", how="outer", validate="one_to_one", indicator=True,
    )
    unmatched = joined.loc[joined["_merge"].ne("both"), "_merge"]
    if not unmatched.empty:
        raise ValueError(f"Customer ID mismatch: {len(unmatched)} IDs occur in only one input.")
    return joined.drop(columns="_merge")


def summarize_risk(joined: pd.DataFrame) -> pd.DataFrame:
    high = joined["risk_band"].eq("High")
    summary = joined.assign(
        high=high, high_spend=joined["monthly_spend"].where(high, 0),
    ).groupby(["segment", "segment_label"], as_index=False).agg(
        customers=("customer_id", "size"),
        high_risk_customers=("high", "sum"),
        high_risk_share=("high", "mean"),
        total_monthly_spend=("monthly_spend", "sum"),
        high_risk_monthly_spend=("high_spend", "sum"),
    )
    with closing(sqlite3.connect(":memory:")) as connection:
        joined.to_sql("segment_risk", connection, index=False)
        sql_summary = pd.read_sql_query(SUMMARY_SQL.read_text(encoding="utf-8"), connection)
    pd.testing.assert_frame_equal(summary, sql_summary, check_dtype=False)
    return summary


def main() -> None:
    records = read_records(FULL_CSV)
    for record in records:
        del record[TARGET]
    scores = score_customers(joblib.load(FOREST_MODEL_PATH), records)
    joined = join_segment_risk(pd.read_csv(SEGMENT_EXPORT), scores)
    summary = summarize_risk(joined)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    joined.to_csv(PROCESSED / "customer_segment_risk.csv", index=False)
    summary.to_csv(PROCESSED / "segment_risk_summary.csv", index=False)
    print(f"Verified {len(joined):,} unique customer matches. Pandas and SQLite summaries agree.")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
