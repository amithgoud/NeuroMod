from pathlib import Path

import pandas as pd
import pytest

from neuromod.config import design, digest, load_config
from neuromod.experiment import experiment


def test_design():
    grid = design(load_config(Path("configs/full.yaml")))
    assert len({r["config_id"] for r in grid}) == 192
    assert len({r["run_id"] for r in grid}) == len(grid) == 960
    assert digest({"b": 2, "a": 1}) == digest({"a": 1, "b": 2})


def test_resume_and_failure(tmp_path, monkeypatch):
    cfg = load_config(Path("configs/smoke.yaml"))
    for factor in ("gain", "attention_suppression", "noise_std"):
        cfg[factor] = cfg[factor][:1]
    records = experiment(cfg, tmp_path)
    curves = pd.read_csv(tmp_path / "curves.csv")
    assert len(curves) == 4
    for record in records:
        row = record["run"]
        assert curves[curves.run_id == row["run_id"]].iloc[-1].val_loss == pytest.approx(row["final_val_loss"])

    def fail(*args):
        raise RuntimeError("injected")

    monkeypatch.setattr("neuromod.experiment.train", fail)
    assert experiment(cfg, tmp_path, True) == records
    with pytest.raises(ValueError, match="Incompatible"):
        experiment(dict(cfg, epochs=3), tmp_path, True)
    failed = experiment(cfg, tmp_path / "failed")
    assert all(r["run"]["status"] == "failed" and "injected" in r["run"]["error"] for r in failed)
