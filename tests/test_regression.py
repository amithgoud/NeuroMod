import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuromod.config import FACTORS
from neuromod.regression import Terms, configuration_permutation, metrics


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


def test_configuration_permutation_preserves_seed_replicates():
    x = pd.DataFrame([[2, 0, 1, 0], [1, 0, 1, 0], [2, 0, 1, 0], [1, 0, 1, 0]], columns=FACTORS)

    class GainOnly:
        def predict(self, frame):
            assert frame.iloc[0].equals(frame.iloc[2])
            assert frame.iloc[1].equals(frame.iloc[3])
            return frame.gain

    importance = configuration_permutation(GainOnly(), x, x.gain, ["b", "a", "b", "a"])
    assert importance["gain"] > 0
    assert all(importance[factor] == 0 for factor in FACTORS[1:])
