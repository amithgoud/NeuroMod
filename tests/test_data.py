import numpy as np

from neuromod.data import benchmark, labels, noisy


def test_benchmark():
    x, y, splits = benchmark(600, 2026)
    other_x, other_y, other_splits = benchmark(600, 2026)
    assert x.shape == (600, 20) and np.isfinite(x).all()
    assert set(y) == {0, 1}
    np.testing.assert_array_equal(x, other_x)
    np.testing.assert_array_equal(y, other_y)
    assert len(set(np.concatenate(list(splits.values())))) == 600
    for key in splits:
        np.testing.assert_array_equal(splits[key], other_splits[key])
    perturbed = noisy(x, 0.3, 2026, 1)
    np.testing.assert_array_equal(perturbed, noisy(x, 0.3, 2026, 1))
    np.testing.assert_array_equal(x[:, :5], perturbed[:, :5])
    np.testing.assert_array_equal(labels(x, np.zeros(600)), labels(perturbed, np.zeros(600)))
