"""Resumable execution using an atomic journal record for each attempted run."""
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd
import torch

from .config import VERSION, design, digest
from .data import benchmark
from .schema import CURVE_COLUMNS, RUN_COLUMNS, write_csv, write_json
from .train import train

LOGGER = logging.getLogger(__name__)


def export(root, records):
    write_csv(root / "runs.csv", pd.DataFrame([r["run"] for r in records], columns=RUN_COLUMNS))
    write_csv(root / "curves.csv", pd.DataFrame([c for r in records for c in r["curves"]], columns=CURVE_COLUMNS))
    write_csv(root / "test_metrics.csv", pd.DataFrame([r["test"] for r in records if r["test"]],
                                                    columns=["run_id", "test_loss", "test_accuracy"]))


def experiment(cfg: dict, root: Path, resume: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents concurrent writers from racing on the same profile.
    lock = root / ".running"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write("Remove this lock only after confirming the writer has stopped.\n")
    try:
        return run_experiment(cfg, root, resume)
    finally:
        lock.unlink()


def run_experiment(cfg, root, resume):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cuda = cfg["device"] == "cuda"
    if cuda and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    data = benchmark(cfg["examples"], cfg["data_seed"])
    splits = {name: indices.tolist() for name, indices in data[2].items()}
    code = {file.name: digest(file.read_text(encoding="utf-8"))
            for name in ("config", "data", "models", "train", "schema", "experiment")
            for file in [Path(__file__).with_name(name + ".py")]}
    manifest = dict(version=VERSION, code_hash=digest(code), config=cfg, config_hash=digest(cfg),
                    split_hash=digest(splits), data_seed=cfg["data_seed"], python=platform.python_version(),
                    platform=platform.platform(), data_rng="NumPy PCG64",
                    batch_seed_offset=100003, noise_seed_salt=913, torch_threads=1,
                    deterministic_algorithms=True,
                    device_name=torch.cuda.get_device_name() if cuda else "cpu",
                    packages={p: version(p) for p in ("torch", "numpy", "pandas", "scikit-learn", "PyYAML")})
    target = root / "manifest.json"
    if target.exists():
        if manifest != json.loads(target.read_text(encoding="utf-8")):
            raise ValueError("Incompatible experiment manifest. Choose a different output directory.")
        if not resume:
            raise ValueError("Existing experiment. Use --resume.")
    elif any(p.name != ".running" for p in root.iterdir()):
        raise ValueError("Choose an empty output directory for a new experiment.")
    else:
        write_json(target, manifest)
    write_csv(root / "benchmark_splits.csv", pd.DataFrame(
        [(name, index) for name, indices in splits.items() for index in indices],
        columns=["split", "example_index"]))
    grid = design(cfg)
    records = []
    for index, row in enumerate(grid, 1):
        journal = root / "journal" / (row["run_id"] + ".json")
        if journal.exists():
            records.append(json.loads(journal.read_text(encoding="utf-8")))
            continue
        start = perf_counter()
        try:
            if cuda:
                torch.cuda.synchronize()
                start = perf_counter()
            metrics, curves, test = train(cfg, row, data)
            if cuda:
                torch.cuda.synchronize()
            status, error = "success", None
        except Exception as exc:
            metrics, curves, test = {}, [], None
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            LOGGER.exception("Training run %s failed", row["run_id"])
        run = dict(row, **metrics, effective_lr=cfg["base_lr"] * row["learning_multiplier"],
                   epochs=cfg["epochs"], device=cfg["device"], profile=cfg["profile"],
                   duration_seconds=perf_counter() - start, status=status, error=error)
        record = dict(run=run, curves=curves, test=test)
        write_json(journal, record)
        records.append(record)
        LOGGER.info("%s %d/%d %s %.2fs", cfg["profile"], index, len(grid), status, run["duration_seconds"])
        if index % 20 == 0:
            export(root, records)
    export(root, records)
    return records
