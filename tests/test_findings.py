import numpy as np
import pandas as pd

from neuromod.findings import interaction, paired_levels, seed_summary
from neuromod.prediction import support


def test_paired_contrasts_keep_only_matched_rows():
    frame = pd.DataFrame({
        "seed": [11, 11, 22], "gain": [1, 2, 2], "attention_suppression": [0] * 3,
        "learning_multiplier": [1] * 3, "noise_std": [0] * 3,
        "final_val_loss": [0.4, 0.3, 0.8],
    })
    paired = paired_levels(frame, "gain", 1, 2)
    result = seed_summary(paired)
    assert np.isclose(result["mean"], -0.1)
    assert result["negative_seeds"] == result["seeds"] == 1


def test_convex_hull_support_checks_joint_settings():
    grid = [[0, 0], [0, 1], [1, 0]]
    assert support(grid, [0, 0]) == "Observed in development"
    assert support(grid, [0.3, 0.3]) == "Interpolation"
    assert support(grid, [0.8, 0.8]) == "Extrapolation"


def test_interaction_compares_within_distinct_seed_blocks():
    pairs = pd.DataFrame({
        "seed": [11, 11, 22], "gain": [1, 1, 1], "learning_multiplier": [1, 1, 1],
        "noise_std": [0, 0.3, 0.3], "final_val_loss_low": [0.4, 0.5, 0.1],
        "final_val_loss_high": [0.3, 0.2, 0.9], "delta": [-0.1, -0.3, 0.8],
    })
    result = interaction(pairs, "noise_std", 0, 0.3)
    assert result.seed.to_list() == [11]
    np.testing.assert_allclose(result.delta, [-0.2])
