"""Synthetic benchmark with stratification and matched distractor noise."""
import numpy as np
from sklearn.model_selection import train_test_split

INFORMATIVE = 5
WIDTH = 20


def labels(features: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    x0, x1, x2, x3, x4 = features[:, :INFORMATIVE].T
    return (1.2*x0 - 0.9*x1 + 0.8*x2*x3 + 0.5*np.sin(x4) + epsilon > 0).astype(np.int64)


def benchmark(size: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((size, WIDTH)).astype(np.float32)
    y = labels(x, rng.normal(0, 0.2, size))
    train, rest = train_test_split(np.arange(size), test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return x, y, {"train": train, "val": val, "test": test}


def noisy(x: np.ndarray, std: float, data_seed: int, split: int) -> np.ndarray:
    result = x.copy()
    rng = np.random.default_rng(np.random.SeedSequence([data_seed, split, 913]))
    result[:, INFORMATIVE:] += std * rng.standard_normal(result[:, INFORMATIVE:].shape)
    return result
