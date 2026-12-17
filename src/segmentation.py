"""Build customer segments from pre-observation behavior."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from src.generate_data import SEED
from src.preprocess import NUMERIC, PROCESSED, clean_predictors

SEGMENT_FEATURES = NUMERIC
CANDIDATE_COUNTS = (2, 3, 4, 5, 6)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROCESSED / "train_snapshots.csv")
    args = parser.parse_args()
    pipeline, scores = fit_segmentation(pd.read_csv(args.train))
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected {pipeline['cluster'].n_clusters} clusters using training silhouette.")


if __name__ == "__main__":
    main()
