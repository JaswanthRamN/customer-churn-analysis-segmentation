import joblib
import numpy as np
import pandas as pd
import pytest

from src.generate_data import generate_customers
from src.preprocess import IDENTIFIER, TARGET, split_snapshots
from src.segmentation import (
    assign_customers, export_segments, fit_segmentation, profile_training, segment_labels,
    segmentation_inputs, validate_segmentation,
)


@pytest.fixture(scope="module")
def fitted():
    train, holdout = split_snapshots(pd.DataFrame(generate_customers(240)))
    pipeline, _ = fit_segmentation(train, (2, 3))
    return train, holdout, pipeline, segment_labels(train, pipeline)


def test_assignments_use_behavior_only_and_cover_each_customer(fitted):
    train, holdout, pipeline, labels = fitted
    training = assign_customers(train, pipeline, labels, "train")
    assigned = assign_customers(holdout, pipeline, labels, "holdout")
    alternate = holdout.assign(churn_30d=1 - holdout[TARGET])
    pd.testing.assert_frame_equal(
        assigned, assign_customers(alternate, pipeline, labels, "holdout")
    )
    assert set(training[IDENTIFIER]).isdisjoint(assigned[IDENTIFIER])
    assert len(assigned) == len(holdout)
    assert assigned["segment_label"].notna().all()
    assert TARGET not in assigned and "plan" not in assigned and "observation_date" not in assigned
    assert profile_training(training, train)["customers"].sum() == len(train)


def test_fitted_preprocessing_uses_training_and_export_round_trips(fitted, tmp_path):
    train, holdout, pipeline, labels = fitted
    np.testing.assert_allclose(
        pipeline["preprocess"]["impute"].statistics_, segmentation_inputs(train).median()
    )
    sizes, sensitivity = validate_segmentation(train, holdout, pipeline)
    assert sizes["training_customers"].sum() == len(train)
    assert sizes["holdout_customers"].sum() == len(holdout)
    assert not sensitivity.empty
    csv_path, model_path = tmp_path / "segments.csv", tmp_path / "segmentation.joblib"
    assigned = assign_customers(holdout, pipeline, labels, "holdout")
    export_segments(assigned, pipeline, labels, csv_path, model_path)
    artifact = joblib.load(model_path)
    pd.testing.assert_frame_equal(
        assigned, assign_customers(holdout, artifact["pipeline"], artifact["labels"], "holdout")
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(csv_path), assigned.sort_values(IDENTIFIER).reset_index(drop=True),
        check_dtype=False,
    )
