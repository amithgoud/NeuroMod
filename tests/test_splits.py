import pandas as pd

from neuromod.statistics import partition


def test_groups_never_cross_boundaries():
    frame = pd.DataFrame({"config_id": [g for g in range(12) for _ in range(4)]})
    train, hold, folds = partition(frame)
    assert not set(frame.iloc[train].config_id) & set(frame.iloc[hold].config_id)
    subset = frame.iloc[train]
    for fit, val in folds:
        assert not set(subset.iloc[fit].config_id) & set(subset.iloc[val].config_id)
