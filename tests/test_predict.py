import joblib
import pandas as pd
import pytest

from src.generate_data import generate_customers
from src.predict import score_customers
from src.train_model import train_and_compare


def test_scoring_validates_inputs_and_is_repeatable_after_serialization(tmp_path):
    training = pd.DataFrame(generate_customers(180))
    model, _ = train_and_compare(training, include_forest=True)
    records = [
        {key: value for key, value in row.items() if key != "churn_30d"}
        for row in generate_customers(8, seed=2020)
    ]
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    first = score_customers(model, records)
    second = score_customers(joblib.load(model_path), records)
    pd.testing.assert_frame_equal(first, second)
    assert first["churn_probability"].between(0, 1).all()
    assert first["risk_band"].eq("High").equals(first["churn_probability"].ge(0.20))
    with pytest.raises(ValueError, match="unexpected columns"):
        score_customers(model, [records[0] | {"churn_30d": 1}])
    with pytest.raises(ValueError, match="duplicate customer ID"):
        score_customers(model, [records[0], records[0]])
    with pytest.raises(ValueError, match="monthly_usage"):
        score_customers(model, [records[0] | {"monthly_usage": -1}])
