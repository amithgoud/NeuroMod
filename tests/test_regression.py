import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuromod.config import FACTORS
from neuromod.regression import Terms, metrics


def test_metrics():
    result = metrics([1, 2, 3], [2, 2, 2])
    assert result == pytest.approx(dict(mae=2/3, rmse=np.sqrt(2/3), r2=0))


def test_predictors_scaling_and_roundtrip(tmp_path):
    train = pd.DataFrame(np.arange(32).reshape(8, 4), columns=FACTORS)
    model = make_pipeline(Terms("Multiple"), StandardScaler(), Ridge()).fit(train, np.arange(8))
    np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, train.mean())
    future = train + 100
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(future), model.predict(future))
