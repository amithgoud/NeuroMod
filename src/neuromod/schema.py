"""Artifact schemas and atomic file replacement."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import json

from .config import FACTORS

RUN_COLUMNS = ("run_id", "config_id", "seed", *FACTORS, "effective_lr", "epochs",
               "final_train_loss", "final_val_loss", "final_val_accuracy", "clean_val_accuracy",
               "convergence_epoch", "duration_seconds", "status", "error", "profile", "device")
CURVE_COLUMNS = ("run_id", "epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy")


@contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, frame, *, index=False):
    with atomic_path(path) as temporary:
        frame.to_csv(temporary, index=index)
