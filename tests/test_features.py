import pandas as pd

from src.features import feature_table
from src.generate_data import generate_customers
from src.preprocess import IDENTIFIER, PREDICTORS, TARGET, predictor_preprocessor, split_snapshots


def test_features_handle_band_edges_and_zero_usage():
    rows = generate_customers(4)
    for row, tenure, usage in zip(rows, [5, 6, 24, 60], [0, 20, 20, 20]):
        row.update(tenure_months=tenure, monthly_usage=usage, monthly_spend=50, support_contacts=2)
    features = feature_table(pd.DataFrame(rows))
    assert list(features["tenure_band"]) == [
        "00-05 months", "06-23 months", "24-59 months", "60+ months",
    ]
    assert pd.isna(features.loc[0, "spend_per_usage_unit"])
    assert pd.isna(features.loc[0, "contacts_per_10_usage_units"])
    assert features.loc[1, "spend_per_usage_unit"] == 2.5
    assert features.loc[1, "contacts_per_10_usage_units"] == 1.0
    assert TARGET not in features and "observation_date" not in features


def test_split_excludes_metadata_from_predictors_and_handles_dirty_input():
    frame = pd.DataFrame(generate_customers(100))
    frame.loc[0, ["plan", "monthly_usage"]] = ["Invalid", -1.0]
    train, holdout = split_snapshots(frame)
    assert len(train) == 75 and len(holdout) == 25
    assert set(train[IDENTIFIER]).isdisjoint(holdout[IDENTIFIER])
    assert abs(train[TARGET].mean() - holdout[TARGET].mean()) < 0.05
    cleaned = pd.concat([train, holdout]).set_index(IDENTIFIER)
    assert cleaned.loc[frame.loc[0, IDENTIFIER], "plan"] == "Unknown"
    assert pd.isna(cleaned.loc[frame.loc[0, IDENTIFIER], "monthly_usage"])
    transform = predictor_preprocessor().fit(train.loc[:, list(PREDICTORS)])
    assert transform.transform(holdout.loc[:, list(PREDICTORS)]).shape[0] == 25



def test_feature_table_matches_sql_for_a_generated_snapshot(tmp_path):
    import sqlite3
    from contextlib import closing

    from src.features import FEATURE_SQL
    from src.generate_data import write_csv
    from src.load_data import load_customers

    rows = generate_customers(50, seed=23)
    rows[0]["monthly_usage"] = 0
    source = tmp_path / "customers.csv"
    database = tmp_path / "customers.sqlite"
    write_csv(source, rows)
    load_customers(source, database)

    with closing(sqlite3.connect(database)) as connection:
        sql = pd.read_sql_query(FEATURE_SQL.read_text(encoding="utf-8"), connection)
    python = feature_table(pd.DataFrame(rows))
    pd.testing.assert_frame_equal(python, sql[python.columns], check_dtype=False)
