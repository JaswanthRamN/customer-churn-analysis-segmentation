"""Build customer segments from pre-observation behavior."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import NUMERIC, clean_predictors

SEGMENT_FEATURES = NUMERIC


def segmentation_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    return clean_predictors(frame).loc[:, list(SEGMENT_FEATURES)]


def segmentation_preprocessor() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
