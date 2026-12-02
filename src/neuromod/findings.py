"""Post-selection factorial summaries from measured classifier runs."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FACTORS
from .eda import TARGET, plt, save
from .schema import write_csv, write_json


def paired_levels(frame, factor, low, high, outcome=TARGET):
    keys = ["seed", *[name for name in FACTORS if name != factor]]
    a = frame.loc[frame[factor].eq(low), [*keys, outcome]]
    b = frame.loc[frame[factor].eq(high), [*keys, outcome]]
    pairs = a.merge(b, on=keys, suffixes=("_low", "_high"), validate="one_to_one")
    return pairs.assign(delta=pairs[outcome + "_high"] - pairs[outcome + "_low"])


def seed_summary(values):
    means = values.groupby("seed").delta.mean()
    if means.empty:
        raise ValueError("No complete matched pairs")
    return dict(mean=float(means.mean()), seed_sd=float(means.std()) if len(means) > 1 else None,
                seeds=len(means), negative_seeds=int(means.lt(0).sum()), matched_rows=len(values))


def interaction(pairs, second, low, high):
    keys = [key for key in pairs if key not in {second, "delta"} and not key.endswith(("_low", "_high"))]
    pivot = pairs.pivot(index=keys, columns=second, values="delta")
    if low not in pivot or high not in pivot:
        return pd.DataFrame(columns=["seed", "delta"])
    matched = pivot[[low, high]].dropna()
    return (matched[high] - matched[low]).rename("delta").reset_index()


def summarize(root: Path):
    """Read finished run artifacts and write descriptive summaries after model selection."""
    runs = pd.read_csv(root / "runs.csv")
    frame = runs.loc[runs.status.eq("success") & np.isfinite(runs[TARGET])].copy()
    table = root / "tables"
    groups = frame.groupby(list(FACTORS), as_index=False).agg(
        mean_loss=(TARGET, "mean"), seed_sd=(TARGET, "std"),
        mean_validation_accuracy=("final_val_accuracy", "mean"), seeds=("seed", "nunique"))
    groups = groups.loc[groups.seeds.eq(runs.seed.nunique())].sort_values("mean_loss")
    write_csv(table / "configuration_ranking.csv", groups)

    summaries = []
    for factor in FACTORS:
        levels = sorted(frame[factor].unique())
        for low, high in zip(levels, levels[1:]):
            pairs = paired_levels(frame, factor, low, high)
            if not pairs.empty:
                summaries.append(dict(factor=factor, low=low, high=high, **seed_summary(pairs)))
    write_csv(table / "factor_contrasts.csv", pd.DataFrame(summaries))

    gain = sorted(frame.gain.unique())
    keys = ["seed", *FACTORS[1:]]
    gain_cells = frame.pivot(index=keys, columns="gain", values=TARGET).dropna()
    curvature = []
    if not gain_cells.empty and len(gain) > 2:
        for value in gain[1:-1]:
            weight = (value - gain[0]) / (gain[-1] - gain[0])
            line = (1 - weight) * gain_cells[gain[0]] + weight * gain_cells[gain[-1]]
            delta = (gain_cells[value] - line).rename("delta").reset_index()
            curvature.append(dict(gain=value, lower_gain=gain[0], upper_gain=gain[-1], **seed_summary(delta)))
    if curvature:
        write_csv(table / "gain_curvature.csv", pd.DataFrame(curvature))

    noise = sorted(frame.noise_std.unique())
    attention = sorted(frame.attention_suppression.unique())
    interactions = []
    if len(noise) > 1:
        for suppression in attention[1:]:
            pairs = paired_levels(frame, "attention_suppression", 0, suppression)
            delta = interaction(pairs, "noise_std", noise[0], noise[-1])
            if not delta.empty:
                interactions.append(dict(suppression=suppression, low_noise=noise[0], high_noise=noise[-1],
                                         **seed_summary(delta)))
    if interactions:
        write_csv(table / "attention_noise_did.csv", pd.DataFrame(interactions))
    cross = []
    for first, second in combinations(FACTORS[:3], 2):
        a, b = frame[first].min(), frame[first].max()
        c, d = frame[second].min(), frame[second].max()
        if a < b and c < d:
            delta = interaction(paired_levels(frame, first, a, b), second, c, d)
            if not delta.empty:
                cross.append(dict(changed_factor=first, low=a, high=b,
                                  conditioning_factor=second, conditioning_low=c, conditioning_high=d,
                                  **seed_summary(delta)))
    if cross:
        write_csv(table / "mechanism_interactions.csv", pd.DataFrame(cross))

    frame["reached_threshold"] = frame.convergence_epoch.notna()
    # Restricted waiting time: no crossing during E observed epochs receives E+1.
    frame["restricted_epochs"] = frame.convergence_epoch.fillna(frame.epochs + 1)
    convergence = frame.groupby("learning_multiplier", as_index=False).agg(
        runs=("run_id", "size"), reached=("reached_threshold", "sum"),
        reach_fraction=("reached_threshold", "mean"), mean_restricted_epochs=("restricted_epochs", "mean"))
    crossing_by_seed = frame.groupby(["learning_multiplier", "seed"], as_index=False).agg(
        mean_restricted_epochs=("restricted_epochs", "mean"))
    convergence["seed_sd_epochs"] = convergence.learning_multiplier.map(
        crossing_by_seed.groupby("learning_multiplier").mean_restricted_epochs.std())
    write_csv(table / "convergence_by_multiplier.csv", convergence)

    neutral = frame.query("gain == 1 and attention_suppression == 0 and learning_multiplier == 1")
    baseline = frame.merge(neutral[["seed", "noise_std", TARGET]], on=["seed", "noise_std"],
                           suffixes=("", "_neutral"), validate="many_to_one")
    baseline["delta"] = baseline[TARGET] - baseline[TARGET + "_neutral"]
    modulated = baseline.loc[~(baseline.gain.eq(1) & baseline.attention_suppression.eq(0)
                             & baseline.learning_multiplier.eq(1))]
    by_seed = modulated.groupby("seed", as_index=False).agg(
        mean_delta=("delta", "mean"), favorable_pairs=("delta", lambda d: d.lt(0).sum()), pairs=("delta", "size"))
    write_csv(table / "baseline_consistency.csv", by_seed)
    best = groups.head(1).merge(baseline, on=list(FACTORS))
    best_cols = ["seed", *FACTORS, TARGET, TARGET + "_neutral", "delta"]
    write_csv(table / "best_matched_baseline.csv", best[best_cols])
    write_json(table / "findings_summary.json", {
        "runs": len(runs), "successful": len(frame), "configurations": runs.config_id.nunique(),
        "epochs": int(runs.epochs.max()), "seeds": sorted(runs.seed.unique().tolist()),
        "best": groups.iloc[0].to_dict() if not groups.empty else None,
        "best_beats_baseline": int(best.delta.lt(0).sum()), "best_baseline_pairs": len(best),
        "best_mean_delta": float(best.delta.mean()) if not best.empty else None,
        "modulated_beats_baseline": int(modulated.delta.lt(0).sum()), "modulated_baseline_pairs": len(modulated),
    })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for factor, ax in zip(("gain", "attention_suppression"), axes):
        seed_means = frame.groupby([factor, "noise_std", "seed"])[TARGET].mean()
        means = seed_means.groupby(level=[0, 1]).agg(["mean", "std"]).reset_index()
        for noise_value, part in means.groupby("noise_std"):
            ax.errorbar(part[factor], part["mean"], yerr=part["std"].fillna(0),
                        marker="o", capsize=3, label=f"Noise SD {noise_value:g}")
        ax.set(xlabel=factor.replace("_", " ").capitalize(), ylabel="Final validation cross entropy")
        ax.legend()
    save(root, "factor_response", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(convergence.learning_multiplier, convergence.reach_fraction, marker="o")
    axes[0].set(xlabel="Learning-rate multiplier", ylabel="Fraction reaching loss threshold", ylim=(0, 1.05))
    axes[1].errorbar(convergence.learning_multiplier, convergence.mean_restricted_epochs,
                     yerr=convergence.seed_sd_epochs.fillna(0), marker="o", capsize=4)
    axes[1].set(xlabel="Learning-rate multiplier", ylabel="Mean restricted epochs ± seed SD")
    save(root, "convergence", fig)
    if not best.empty:
        learning = pd.read_csv(root / "curves.csv")
        example = best.sort_values("seed").iloc[0]
        control = neutral.loc[neutral.seed.eq(example.seed) & neutral.noise_std.eq(example.noise_std)].iloc[0]
        fig, ax = plt.subplots(figsize=(7, 4))
        for row, label in [(example, "Lowest mean-loss configuration"), (control, "Matched neutral")]:
            trace = learning.loc[learning.run_id.eq(row.run_id)]
            ax.plot(trace.epoch, trace.val_loss, label=label)
        ax.set(xlabel="Epoch", ylabel="Validation cross entropy", title=f"Representative paired run · seed {example.seed}")
        ax.legend()
        save(root, "matched_learning_curves", fig)
