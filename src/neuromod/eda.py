"""Descriptive tables and plots for the experimental design."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FACTORS
from .schema import write_csv, write_json

TARGET = "final_val_loss"


def save(root: Path, name: str, fig):
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=130)
    plt.close(fig)


def describe(root, runs, train, curves):
    tables = root / "tables"
    counts = runs.groupby(list(FACTORS)).agg(attempted=("run_id", "size"),
                                             failed=("status", lambda s: s.ne("success").sum()))
    counts["failure_rate"] = counts.failed / counts.attempted
    write_csv(tables / "condition_counts.csv", counts, index=True)
    write_json(tables / "audit.json", dict(
        rows=len(runs), columns=len(runs.columns), types=runs.dtypes.astype(str).to_dict(),
        missing=runs.isna().sum().to_dict(), duplicate_ids=int(runs.run_id.duplicated().sum()),
        configurations=runs.config_id.nunique(), failed=int(runs.status.ne("success").sum()),
        excluded=int((runs.status.ne("success") | ~np.isfinite(runs[TARGET])).sum()),
        replicate_counts=runs.groupby("config_id").size().value_counts().sort_index().to_dict()))
    if train.empty:
        return
    sample = train[[*FACTORS, TARGET]]
    write_csv(tables / "descriptive.csv", sample.describe().T, index=True)
    for method in ("pearson", "spearman"):
        correlation = sample.corr(method=method)
        write_csv(tables / f"{method}.csv", correlation, index=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(correlation, vmin=-1, vmax=1, cmap="vlag", annot=True, ax=ax)
        save(root, method, fig)

    fig, ax = plt.subplots()
    ax.hist(train[TARGET], bins="auto")
    ax.set(xlabel="Final validation cross entropy", ylabel="Runs")
    save(root, "target", fig)
    for kind in ("box", "scatter"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for factor, ax in zip(FACTORS, axes.flat):
            if kind == "box":
                sns.boxplot(data=train, x=factor, y=TARGET, ax=ax)
            else:
                sns.scatterplot(data=train, x=factor, y=TARGET, ax=ax)
        save(root, kind, fig)

    subset = curves[curves.run_id.isin(train.run_id)]
    if not subset.empty:
        fig, ax = plt.subplots()
        subset.groupby("epoch")[["train_loss", "val_loss"]].mean().plot(ax=ax)
        ax.set(ylabel="Mean cross entropy")
        save(root, "learning_curves", fig)

    # Pair every configuration with the same seed and noise baseline when available.
    neutral = train.query("gain == 1 and attention_suppression == 0 and learning_multiplier == 1")
    pairs = train.merge(neutral[["seed", "noise_std", TARGET]], on=["seed", "noise_std"],
                        suffixes=("", "_baseline"), validate="many_to_one")
    pairs["loss_change"] = pairs[TARGET] - pairs[TARGET + "_baseline"]
    write_csv(tables / "paired_baseline.csv", pairs[["config_id", "seed", *FACTORS, "loss_change"]])
    if not pairs.empty:
        fig, ax = plt.subplots()
        sns.boxplot(data=pairs, x="noise_std", y="loss_change", ax=ax)
        ax.axhline(0, color="black", linewidth=1)
        ax.set(ylabel="Validation loss minus matched baseline")
        save(root, "baseline", fig)

    # Average configurations matched across every observed attention × noise cell.
    cells = len(train.attention_suppression.unique()) * len(train.noise_std.unique())
    matched = train.groupby(["seed", "gain", "learning_multiplier"]).filter(lambda g: len(g) == cells)
    seed_means = matched.groupby(["seed", "attention_suppression", "noise_std"], as_index=False)[TARGET].mean()
    summary = seed_means.groupby(["attention_suppression", "noise_std"])[TARGET].agg(["mean", "std", "count"]).reset_index()
    write_csv(tables / "interaction_seed_summary.csv", summary)
    if not summary.empty:
        fig, ax = plt.subplots()
        for level, group in summary.groupby("attention_suppression"):
            ax.errorbar(group.noise_std, group["mean"], yerr=group["std"].fillna(0),
                        marker="o", label=f"Suppression {level:g}")
        ax.legend()
        ax.set(xlabel="Distractor noise SD", ylabel="Mean validation loss ± seed SD")
        save(root, "interaction", fig)


def final_contrasts(root, rows):
    """Summarize predeclared matched comparisons after surrogate selection."""
    neutral = rows.query("gain == 1 and attention_suppression == 0 and learning_multiplier == 1")
    pairs = rows.merge(neutral[["seed", "noise_std", TARGET]], on=["seed", "noise_std"],
                       suffixes=("", "_baseline"), validate="many_to_one")
    pairs["loss_change"] = pairs[TARGET] - pairs[TARGET + "_baseline"]
    write_csv(root / "tables" / "final_paired_baseline.csv",
              pairs[["config_id", "seed", *FACTORS, "loss_change"]])
    if not pairs.empty:
        fig, ax = plt.subplots()
        sns.boxplot(data=pairs, x="noise_std", y="loss_change", ax=ax)
        ax.axhline(0, color="black", linewidth=1)
        ax.set(xlabel="Distractor noise SD", ylabel="Final cross entropy minus matched baseline")
        save(root, "final_paired_baseline", fig)

    # Hold gain, multiplier, noise and seed fixed to isolate the attention gate.
    keys = ["seed", "gain", "learning_multiplier", "noise_std"]
    ungated = rows.loc[rows.attention_suppression.eq(0), [*keys, TARGET]]
    gated = rows.loc[rows.attention_suppression.gt(0)].merge(
        ungated, on=keys, suffixes=("", "_ungated"), validate="many_to_one")
    gated["loss_change"] = gated[TARGET] - gated[TARGET + "_ungated"]
    seed_means = gated.groupby(["noise_std", "attention_suppression", "seed"], as_index=False).agg(
        loss_change=("loss_change", "mean"), matched_pairs=("loss_change", "size"))
    summary = seed_means.groupby(["noise_std", "attention_suppression"], as_index=False).agg(
        mean_loss_change=("loss_change", "mean"), seed_sd=("loss_change", "std"),
        seed_count=("seed", "size"), matched_pairs=("matched_pairs", "sum"))
    write_csv(root / "tables" / "attention_seed_contrasts.csv", seed_means)
    write_csv(root / "tables" / "attention_contrast_summary.csv", summary)
