"""Build customer segments from pre-observation behavior."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from src.generate_data import ROOT, SEED
from src.load_data import DATABASE
from src.preprocess import IDENTIFIER, NUMERIC, PROCESSED, TARGET, clean_predictors

SEGMENT_FEATURES = NUMERIC
CANDIDATE_COUNTS = (2, 3, 4, 5, 6)
PROFILE_SQL = ROOT / "sql/05_segment_summary.sql"
DESCRIPTORS = {
    "tenure_months": ("longer tenure", "shorter tenure"),
    "monthly_spend": ("higher spend", "lower spend"),
    "monthly_usage": ("higher usage", "lower usage"),
    "support_contacts": ("more support contacts", "fewer support contacts"),
}


def segmentation_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    return clean_predictors(frame).loc[:, list(SEGMENT_FEATURES)]


def segmentation_preprocessor() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])


def fit_segmentation(
    train: pd.DataFrame, cluster_counts: tuple[int, ...] = CANDIDATE_COUNTS
) -> tuple[Pipeline, pd.DataFrame]:
    counts = sorted(set(cluster_counts))
    if not counts or counts[0] < 2 or counts[-1] >= len(train):
        raise ValueError("Cluster counts must be at least two and below the training size.")
    preprocessor = segmentation_preprocessor()
    features = preprocessor.fit_transform(segmentation_inputs(train))
    fitted = {}
    rows = []
    with threadpool_limits(limits=1):
        for count in counts:
            model = KMeans(n_clusters=count, random_state=SEED, n_init=20).fit(features)
            sizes = np.bincount(model.labels_, minlength=count)
            if not sizes.all():
                raise ValueError(f"Could not fit {count} nonempty clusters to distinct behavior.")
            score = silhouette_score(features, model.labels_)
            fitted[count] = model
            rows.append({
                "clusters": count, "inertia": model.inertia_, "silhouette": score,
                "smallest_cluster": int(sizes.min()),
            })
    scores = pd.DataFrame(rows)
    selected = int(scores.sort_values(["silhouette", "clusters"], ascending=[False, True])
                   .iloc[0]["clusters"])
    pipeline = Pipeline([("preprocess", preprocessor), ("cluster", fitted[selected])])
    return pipeline, scores


def segment_labels(train: pd.DataFrame, pipeline: Pipeline) -> dict[int, str]:
    values = segmentation_inputs(train)
    clusters = pipeline.predict(values)
    scaled = pd.DataFrame(pipeline["preprocess"].transform(values), columns=SEGMENT_FEATURES)
    means = scaled.assign(segment=clusters).groupby("segment").mean()
    labels = {}
    for segment, center in means.iterrows():
        strongest = center.abs().nlargest(2).index
        traits = [DESCRIPTORS[feature][int(center[feature] < 0)] for feature in strongest]
        label = " / ".join(traits).capitalize()
        if label in labels.values():
            label = f"{label} (cluster {segment})"
        labels[int(segment)] = label
    return labels


def assign_customers(
    frame: pd.DataFrame, pipeline: Pipeline, labels: dict[int, str], split: str,
) -> pd.DataFrame:
    values = segmentation_inputs(frame)
    assignments = pd.DataFrame({
        IDENTIFIER: frame[IDENTIFIER],
        "segment": pipeline.predict(values),
        "split": split,
    })
    assignments["segment_label"] = assignments["segment"].map(labels)
    return assignments.join(values)[
        [IDENTIFIER, "segment", "segment_label", "split", *SEGMENT_FEATURES]
    ]


def profile_training(assignments: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    outcomes = train[[IDENTIFIER, TARGET]]
    groups = assignments.merge(outcomes, on=IDENTIFIER, validate="one_to_one")
    if len(groups) != len(train) or len(groups) != len(assignments):
        raise ValueError("Training assignments and outcomes must contain the same customer IDs.")
    return groups.groupby(["segment", "segment_label"], as_index=False).agg(
        customers=(IDENTIFIER, "size"),
        mean_monthly_spend=("monthly_spend", "mean"),
        mean_monthly_usage=("monthly_usage", "mean"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_support_contacts=("support_contacts", "mean"),
        training_churn_rate=(TARGET, "mean"),
    )


def profile_training_sql(assignments: pd.DataFrame, database: Path = DATABASE) -> pd.DataFrame:
    with closing(sqlite3.connect(database)) as connection:
        connection.execute(
            "CREATE TEMP TABLE segment_assignments "
            "(customer_id TEXT PRIMARY KEY, segment INTEGER, segment_label TEXT)"
        )
        connection.executemany(
            "INSERT INTO segment_assignments VALUES (?, ?, ?)",
            assignments[[IDENTIFIER, "segment", "segment_label"]].itertuples(index=False, name=None),
        )
        return pd.read_sql_query(PROFILE_SQL.read_text(encoding="utf-8"), connection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROCESSED / "train_snapshots.csv")
    parser.add_argument("--holdout", type=Path, default=PROCESSED / "holdout_snapshots.csv")
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    train, holdout = pd.read_csv(args.train), pd.read_csv(args.holdout)
    pipeline, scores = fit_segmentation(train)
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected {pipeline['cluster'].n_clusters} clusters using training silhouette.")
    labels = segment_labels(train, pipeline)
    training = assign_customers(train, pipeline, labels, "train")
    held_out = assign_customers(holdout, pipeline, labels, "holdout")
    profiles = profile_training(training, train)
    pd.testing.assert_frame_equal(
        profiles, profile_training_sql(training, args.database), check_dtype=False
    )
    print(profiles.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("Holdout customers per cluster:", held_out["segment"].value_counts().sort_index().to_dict())
    if args.figures:
        from src.reporting import segmentation_figures

        for path in segmentation_figures(training, held_out, pipeline):
            print(path)


if __name__ == "__main__":
    main()
