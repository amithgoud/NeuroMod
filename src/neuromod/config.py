"""Configuration validation and deterministic experiment identities."""
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random

import yaml

FACTORS = ("gain", "attention_suppression", "learning_multiplier", "noise_std")
VERSION = "1"


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Expected a configuration mapping")
    if cfg.get("profile") not in {"smoke", "pilot", "full"} or cfg.get("device") not in {"cpu", "cuda"}:
        raise ValueError("Invalid profile or device")
    for key in ("examples", "epochs", "batch_size", "data_seed", "order_seed"):
        if type(cfg.get(key)) is not int or cfg[key] < (0 if key.endswith("seed") else 1):
            raise ValueError(f"Invalid {key}")
    if cfg["examples"] < 50:
        raise ValueError("At least 50 examples are required")
    for key in ("base_lr", "threshold"):
        if not isinstance(cfg.get(key), (int, float)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    limits = (lambda x: x > 0, lambda x: 0 <= x <= 1, lambda x: x > 0, lambda x: x >= 0)
    for key, valid in zip(FACTORS, limits):
        values = cfg.get(key)
        if not isinstance(values, list) or not values or any(
            type(x) not in (int, float) or not math.isfinite(x) or not valid(x) for x in values
        ) or len(set(values)) != len(values):
            raise ValueError(f"Invalid factor levels for {key}")
        cfg[key] = list(map(float, values))
    seeds = cfg.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonnegative 32-bit training seeds")
    return cfg


def design(cfg: dict) -> list[dict]:
    rows = []
    config_hash = digest(cfg)
    for combination in product(*(cfg[key] for key in FACTORS)):
        factors = dict(zip(FACTORS, combination))
        config_id = digest(factors)
        for seed in cfg["seeds"]:
            rows.append(dict(factors, config_id=config_id, seed=seed,
                             run_id=digest([VERSION, config_hash, factors, seed])))
    random.Random(cfg["order_seed"]).shuffle(rows)
    return rows
