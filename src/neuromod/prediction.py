"""Support checks for surrogate prediction within the development design."""
import numpy as np
from scipy.optimize import linprog


def support(grid, values):
    """Classify a point relative to the convex hull of development settings."""
    points = np.asarray(grid, dtype=float)
    target = np.asarray(values, dtype=float)
    if np.isclose(points, target, rtol=0, atol=1e-9).all(axis=1).any():
        return "Observed in development"
    if (target < points.min(axis=0)).any() or (target > points.max(axis=0)).any():
        return "Extrapolation"
    fit = linprog(np.zeros(len(points)), A_eq=np.vstack([points.T, np.ones(len(points))]),
                  b_eq=np.r_[target, 1], method="highs")
    return "Interpolation" if fit.success else "Extrapolation"
