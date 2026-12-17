"""Build customer segments from pre-observation behavior."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from src.generate_data import ROOT, SEED
from src.load_data import DATABASE
from src.preprocess import IDENTIFIER, NUMERIC, PROCESSED, TARGET, clean_predictors

SEGMENT_FEATURES = NUMERIC
CANDIDATE_COUNTS = (2, 3, 4, 5, 6)
PROFILE_SQL = ROOT / "sql/05_segment_summary.sql"
SEGMENT_EXPORT = ROOT / "reports/customer_segments.csv"
MODEL_PATH = ROOT / "models/customer_segmentation.joblib"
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


def validate_segmentation(
    train: pd.DataFrame, holdout: pd.DataFrame, pipeline: Pipeline,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = pipeline["cluster"].n_clusters
    train_features = segmentation_inputs(train)
    holdout_features = segmentation_inputs(holdout)
    training_labels = pipeline.predict(train_features)
    holdout_labels = pipeline.predict(holdout_features)
    repeated, _ = fit_segmentation(train, (selected,))
    if not (
        np.array_equal(training_labels, repeated.predict(train_features))
        and np.array_equal(holdout_labels, repeated.predict(holdout_features))
    ):
        raise ValueError("Repeated training with the same seed changed cluster assignments.")

    sizes = pd.DataFrame({
        "segment": range(selected),
        "training_customers": np.bincount(training_labels, minlength=selected),
        "holdout_customers": np.bincount(holdout_labels, minlength=selected),
    })
    if (sizes["training_customers"] == 0).any():
        raise ValueError("The selected model has an empty training segment.")

    comparisons = []
    for count in (selected - 1, selected + 1):
        if 2 <= count < len(train):
            alternative, _ = fit_segmentation(train, (count,))
            agreement = adjusted_rand_score(holdout_labels, alternative.predict(holdout_features))
            comparisons.append({"clusters": count, "holdout_adjusted_rand": agreement})
    return sizes, pd.DataFrame(comparisons, columns=["clusters", "holdout_adjusted_rand"])


def export_segments(
    assignments: pd.DataFrame, pipeline: Pipeline, labels: dict[int, str],
    output: Path = SEGMENT_EXPORT, model_path: Path = MODEL_PATH,
) -> None:
    if assignments[IDENTIFIER].duplicated().any() or assignments["segment_label"].isna().any():
        raise ValueError("Each exported customer must have exactly one labeled assignment.")
    output.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    assignments.sort_values(IDENTIFIER).to_csv(output, index=False, lineterminator="\n")
    joblib.dump({"pipeline": pipeline, "labels": labels}, model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROCESSED / "train_snapshots.csv")
    parser.add_argument("--holdout", type=Path, default=PROCESSED / "holdout_snapshots.csv")
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--output", type=Path, default=SEGMENT_EXPORT)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--diagnostics-dir", type=Path, default=PROCESSED)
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
    if args.export:
        sizes, sensitivity = validate_segmentation(train, holdout, pipeline)
        assignments = pd.concat([training, held_out], ignore_index=True)
        export_segments(assignments, pipeline, labels, args.output, args.model)
        args.diagnostics_dir.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.diagnostics_dir / "segmentation_scores.csv", index=False)
        sizes.to_csv(args.diagnostics_dir / "segmentation_sizes.csv", index=False)
        sensitivity.to_csv(args.diagnostics_dir / "segmentation_sensitivity.csv", index=False)
        profiles.to_csv(args.diagnostics_dir / "segmentation_profiles.csv", index=False)
        print("Repeated training reproduced the training and holdout assignments.")
        print(sizes.to_string(index=False))
        print(sensitivity.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        print(f"Exported {len(assignments):,} customers to {args.output}.")
        print(f"Saved the fitted pipeline and labels to {args.model}.")
    if args.figures:
        from src.reporting import segmentation_figures

        for path in segmentation_figures(training, held_out, pipeline):
            print(path)


if __name__ == "__main__":
    main()
