"""Readback checks for experiment and analysis artifacts."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import FACTORS, design, digest
from .regression import metrics
from .schema import write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root: Path):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    require(digest(cfg) == manifest["config_hash"], "Config hash mismatch")
    source_files = ("config", "data", "models", "train", "schema", "experiment")
    source_hashes = {name + ".py": digest(Path(__file__).with_name(name + ".py").read_text(encoding="utf-8"))
                     for name in source_files}
    require(digest(source_hashes) == manifest["code_hash"], "Training source hash differs from manifest")
    benchmark = pd.read_csv(root / "benchmark_splits.csv")
    indices = {split: records.example_index.tolist() for split, records in benchmark.groupby("split", sort=False)}
    require(digest(indices) == manifest["split_hash"], "Benchmark split hash mismatch")
    require(set(benchmark.example_index) == set(range(cfg["examples"]))
            and not benchmark.example_index.duplicated().any(), "Benchmark split overlap or missing examples")
    runs = pd.read_csv(root / "runs.csv")
    expected = pd.DataFrame(design(cfg))
    pd.testing.assert_frame_equal(runs[expected.columns].reset_index(drop=True), expected,
                                  check_dtype=False)
    require(runs.status.isin(["success", "failed"]).all(), "Unexpected run status")
    good = runs[runs.status.eq("success")].set_index("run_id")
    failed = runs[runs.status.eq("failed")]
    require(failed.error.notna().all(), "Missing failure reason")
    curves = pd.read_csv(root / "curves.csv")
    require(set(curves.run_id) == set(good.index)
            and not curves.duplicated(["run_id", "epoch"]).any()
            and curves.groupby("run_id").epoch.apply(lambda e: sorted(e) == list(range(1, cfg["epochs"] + 1))).all(),
            "Learning curve coverage mismatch")
    last = curves.loc[curves.epoch.eq(cfg["epochs"])].set_index("run_id").loc[good.index]
    for run_col, curve_col in (("final_val_loss", "val_loss"), ("final_train_loss", "train_loss"),
                               ("final_val_accuracy", "val_accuracy")):
        np.testing.assert_allclose(good[run_col], last[curve_col], rtol=1e-12, atol=1e-14)
    crossings = curves.loc[curves.val_loss.le(cfg["threshold"])].groupby("run_id").epoch.min()
    np.testing.assert_allclose(good.convergence_epoch, crossings.reindex(good.index), equal_nan=True)
    tests = pd.read_csv(root / "test_metrics.csv")
    require(set(tests.run_id) == set(good.index) and not tests.run_id.duplicated().any()
            and tests.test_accuracy.between(0, 1).all() and np.isfinite(tests.test_loss).all(),
            "Classifier test metrics mismatch")
    expected_journal = set(runs.run_id)
    require({p.stem for p in (root / "journal").glob("*.json")} == expected_journal, "Journal coverage mismatch")
    curve_groups = dict(tuple(curves.groupby("run_id", sort=False)))
    test_rows = tests.set_index("run_id")
    for row in runs.itertuples():
        record = json.loads((root / "journal" / (row.run_id + ".json")).read_text(encoding="utf-8"))
        source = record["run"]
        require(source["run_id"] == row.run_id and source["status"] == row.status,
                f"Journal status mismatch for {row.run_id}")
        if row.status == "success":
            require(np.isclose(source["final_val_loss"], row.final_val_loss, rtol=1e-12),
                    f"Journal loss mismatch for {row.run_id}")
            pd.testing.assert_frame_equal(curve_groups[row.run_id].reset_index(drop=True),
                                          pd.DataFrame(record["curves"])[list(curves.columns)],
                                          check_dtype=False)
            np.testing.assert_allclose(test_rows.loc[row.run_id, ["test_loss", "test_accuracy"]].to_numpy(dtype=float),
                                       [record["test"]["test_loss"], record["test"]["test_accuracy"]])
        else:
            require(record["test"] is None and not record["curves"] and source["error"] == row.error,
                    f"Failed-run journal mismatch for {row.run_id}")
    assignments = pd.read_csv(root / "splits.csv")
    require(set(assignments.run_id) == set(runs.run_id) and not assignments.run_id.duplicated().any(),
            "Surrogate split coverage mismatch")
    require(assignments.set_index("run_id").loc[runs.run_id, "config_id"].to_list() == runs.config_id.to_list(),
            "Surrogate split configuration IDs differ from run records")
    active = assignments.loc[assignments.split.ne("excluded")]
    require(active.groupby("config_id").split.nunique().eq(1).all(), "Holdout configuration leakage")
    require(active.loc[active.split.eq("train")].groupby("config_id").cv_validation_fold.nunique().eq(1).all(),
            "Cross-validation configuration leakage")
    require(set(active.run_id) == set(good.index), "Unaccounted usable runs")
    result = dict(runs=len(runs), successful=len(good), failed=len(failed), epochs=len(curves),
                  test_rows=len(tests), configurations=runs.config_id.nunique(),
                  holdout_configurations=active.loc[active.split.eq("holdout")].config_id.nunique(),
                  duration_seconds=float(runs.duration_seconds.sum()))
    if cfg["profile"] != "smoke":
        meta = json.loads((root / "models/metadata.json").read_text(encoding="utf-8"))
        preds = pd.read_csv(root / "tables/holdout_predictions.csv")
        scored = pd.read_csv(root / "tables/holdout_metrics.csv").set_index("model")
        require(set(scored.index) == set(preds.model) and not scored.index.duplicated().any(),
                "Regression holdout model coverage mismatch")
        hold_ids = set(active.loc[active.split.eq("holdout"), "run_id"])
        for name, values in preds.groupby("model"):
            require(set(values.run_id) == hold_ids and not values.run_id.duplicated().any(),
                    f"Holdout coverage mismatch for {name}")
            np.testing.assert_allclose(values.final_val_loss, good.loc[values.run_id, "final_val_loss"])
            for metric, value in metrics(values.final_val_loss, values.predicted).items():
                np.testing.assert_allclose(scored.loc[name, metric], value)
        selected = preds.loc[preds.model.eq(meta["model"])]
        cv = pd.read_csv(root / "tables/cv_metrics.csv")
        eligible = cv.loc[cv.rmse_mean.le(cv.rmse_mean.min() * 1.01)].iloc[0]
        require(meta["model"] == eligible.model and np.isclose(meta["cv_rmse"], eligible.rmse_mean),
                "Saved winner does not match the development selection rule")
        pipeline = joblib.load(root / "models/winner.joblib")
        np.testing.assert_allclose(pipeline.predict(good.loc[selected.run_id, list(FACTORS)]), selected.predicted)
        result.update(winner=meta["model"], cv_rmse=meta["cv_rmse"], **scored.loc[meta["model"]].to_dict())
    write_json(root / "tables" / "verification.json", result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    for directory in parser.parse_args().roots:
        print(directory, verify(directory))
