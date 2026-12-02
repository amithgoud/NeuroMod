"""Export a self-contained Markdown and figure package from verified local artifacts."""
import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from .config import FACTORS
from .eda import plt, save

TABLES = (
    "verification.json", "audit.json", "condition_counts.csv", "descriptive.csv", "pearson.csv",
    "spearman.csv", "coefficients.csv", "ols_summary.csv", "diagnostics.csv", "bootstrap_intervals.csv",
    "cv_metrics.csv", "holdout_metrics.csv", "feature_selection.csv", "permutation_importance.csv",
    "findings_summary.json", "factor_contrasts.csv", "gain_curvature.csv", "attention_contrast_summary.csv",
    "attention_noise_did.csv", "mechanism_interactions.csv", "convergence_by_multiplier.csv", "configuration_ranking.csv",
    "baseline_consistency.csv", "best_matched_baseline.csv",
)


def markdown(frame):
    if frame.empty:
        return "No eligible matched rows."
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in frame.itertuples(index=False, name=None):
        cells = [f"{value:.6g}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diagram(directory, name, title, boxes):
    fig, ax = plt.subplots(figsize=(13, 2.6))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=19, fontweight="bold", color="#173549", pad=16)
    centers = np.linspace(.12, .88, len(boxes))
    for center, (heading, body) in zip(centers, boxes):
        ax.text(center, .47, heading + "\n" + body, transform=ax.transAxes, ha="center", va="center",
                fontsize=10, linespacing=1.5, color="#16364a",
                bbox=dict(boxstyle="round,pad=.75", fc="#e1f0f5", ec="#44839b"))
    for left, right in zip(centers, centers[1:]):
        ax.annotate("", xy=(right - .103, .47), xytext=(left + .103, .47), xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->", color="#36758a", lw=1.5))
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def export(root: Path, destination: Path):
    check = json.loads((root / "tables/verification.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    label = cfg.get("design_label", cfg["profile"])
    result = json.loads((root / "tables/findings_summary.json").read_text(encoding="utf-8"))
    tables = destination / "tables"
    figures = destination / "figures"
    diagrams = destination / "diagrams"
    for directory in (tables, figures, diagrams):
        directory.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        copy2(root / "tables" / name, tables / name)
    copy2(root / "manifest.json", tables / "experiment_manifest.json")
    for name in ("target", "pearson", "spearman", "extended_diagnostics", "extended_bootstrap",
                 "factor_response", "convergence", "learning_curves", "matched_learning_curves",
                 "final_paired_baseline", "holdout"):
        copy2(root / "figures" / (name + ".png"), figures / (name + ".png"))

    def read(name):
        return pd.read_csv(tables / (name + ".csv"))

    cv, hold = read("cv_metrics"), read("holdout_metrics")
    fit = cv.merge(hold, on="model").sort_values("rmse_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    fit.set_index("model")[["rmse_mean", "rmse"]].rename(
        columns={"rmse_mean": "Grouped development CV", "rmse": "Configuration holdout"}).plot.barh(
        ax=ax, color=["#39758d", "#d78c43"])
    ax.invert_yaxis()
    ax.set(xlabel="RMSE in validation cross-entropy units", ylabel="", title=f"Surrogate comparison · {label}")
    save(destination, "model_comparison", fig)
    importance = read("permutation_importance").groupby("factor").rmse_increase.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(8, 4))
    importance["mean"].sort_values().plot.barh(ax=ax, color="#39758d")
    ax.set(xlabel="Mean fold increase in RMSE after permutation", ylabel="", title="Surrogate feature importance")
    ax.axvline(0, color="black", linewidth=.8)
    save(destination, "feature_importance", fig)
    diagram(diagrams, "architecture", "Two models, two prediction tasks", [
        ("Synthetic examples", "20 features · binary labels"), ("Model A", "20 → 64 → 32 → 2"),
        ("Experimental rows", "Factors → measured loss"), ("Model B", "Factors → predicted loss")])
    diagram(diagrams, "workflow", "Experimental and statistical workflow", [
        ("Classifier", "Fixed splits and seeded runs"), ("Development", "Grouped EDA and tuning"),
        ("Holdout", "Frozen surrogate evaluation"), ("Interpretation", "Matched factorial contrasts")])
    diagram(diagrams, "dataset", "Controlled benchmark generation", [
        ("Draw inputs", "20 standard-normal features"), ("Generate labels", "Signal from x₀–x₄ plus ε"),
        ("Split examples", "60/20/20 stratified"), ("Add corruption", "Noise on x₅–x₁₉ only")])
    diagram(diagrams, "mechanisms", "Static modulation controls", [
        ("Input gate", "Distractors × (1 − s)"), ("Activation gain", "Hidden tanh(g × preactivation)"),
        ("SGD multiplier", "Effective step size η × m")])

    best = result["best"]
    best_test = pd.read_csv(root / "runs.csv").merge(pd.read_csv(root / "test_metrics.csv"), on="run_id")
    for key in FACTORS:
        best_test = best_test.loc[np.isclose(best_test[key], best[key])]
    selected = hold.set_index("model").loc[check["winner"]]
    diagnostics = read("diagnostics")[["model", "shapiro_p", "breusch_pagan_p", "reset_p", "bootstrap_failures"]]
    coefficients = read("coefficients")
    extended = diagnostics.set_index("model").loc["Extended"]
    max_vif = coefficients.loc[coefficients.model.eq("Extended"), "vif"].max()
    effects = coefficients.loc[
        ((coefficients.model == "Simple") & (coefficients.term == "gain"))
        | ((coefficients.model == "Extended") & coefficients.term.isin(["gain_squared", "attention_noise"])),
        ["model", "term", "coefficient", "p", "holm_p"]]
    intervals = read("bootstrap_intervals").merge(effects[["model", "term"]], on=["model", "term"])
    split = pd.read_csv(root / "splits.csv")
    counts = split.groupby("split").agg(runs=("run_id", "size"), configurations=("config_id", "nunique")).reset_index()
    headline = (f"The **{label}** design measured {check['successful']} successful runs out of {check['runs']} "
                f"across {check['configurations']} configurations, with {check['failed']} failures. "
                f"It generated {check['epochs']:,} learning-curve rows and {check['test_rows']} classifier test rows.")
    best_label = ", ".join(f"{key}={best[key]:g}" for key in FACTORS)
    benchmark = pd.read_csv(root / "benchmark_splits.csv").split.value_counts()
    winner = (f"{check['winner']} was selected by grouped development CV (RMSE {check['cv_rmse']:.6f}). "
              f"On {check['holdout_configurations']} held-out configurations it achieved MAE {selected.mae:.6f}, "
              f"RMSE {selected.rmse:.6f} and R² {selected.r2:.6f}.")
    gain_effects = read("factor_contrasts").query("factor == 'gain'").drop(columns="factor")
    curvature = read("gain_curvature")
    gain_directions = ", ".join(f"{row.low:g}→{row.high:g} ({row.mean:+.5f})"
                                for row in gain_effects.itertuples())
    gate = read("attention_contrast_summary")
    noise_interaction = read("attention_noise_did")
    strongest_gate = noise_interaction.loc[noise_interaction.suppression.idxmax()]
    interaction_ols = effects.loc[effects.term.eq("attention_noise"), "coefficient"].iloc[0]
    interaction_note = ("The matched endpoint contrast and fitted OLS interaction have opposite signs. "
                        "The OLS slope uses development settings and imposes a linear interaction across levels. "
                        "The matched contrast uses the specified endpoints and the complete factorial blocks. "
                        "Treat the robustness result as design-specific." if interaction_ols * strongest_gate["mean"] < 0
                        else "The matched endpoint contrast and fitted OLS interaction point in the same direction. "
                             "The two quantities use different data subsets and scales.")
    convergence = read("convergence_by_multiplier")
    baseline_consistency = read("baseline_consistency")
    waits = ", ".join(f"{row.learning_multiplier:g} ({row.mean_restricted_epochs:.2f} epochs)"
                      for row in convergence.itertuples())
    details = f"""# Research findings

{headline}

## Gain and nonlinearity

The matched mean changes in cross entropy were {gain_directions}. Negative changes favor the higher setting. Holding noise, gate, learning multiplier and seed fixed, each interior gain lies {'below' if curvature['mean'].lt(0).all() else 'at or above' if curvature['mean'].ge(0).all() else 'on different sides of'} the line joining endpoint losses on average. This comparison describes curvature across the studied levels. The OLS curvature coefficient below uses a separate estimand.

{markdown(gain_effects)}

{markdown(curvature)}

![Factor response by distractor noise](figures/factor_response.png)

## Attention and robustness

Positive suppression is compared with zero at the same seed, gain, learning multiplier and noise. The difference-in-differences subtracts the suppression effect at the lowest noise from the effect at the highest noise. Negative values mean a larger measured suppression benefit at the higher noise. This is robustness under matched train and validation noise on known distractors. Generalization to unexpected test-time corruption remains untested.

At suppression {strongest_gate.suppression:g}, the mean suppression benefit {'grew' if strongest_gate["mean"] < 0 else 'shrank or stayed unchanged'} from noise SD {strongest_gate.low_noise:g} to {strongest_gate.high_noise:g}. The paired difference was {strongest_gate["mean"]:+.6f} (seed SD {strongest_gate.seed_sd:.6f}). Judge its size against the separate suppression effects and five-seed variability.

{markdown(gate)}

{markdown(noise_interaction)}

## Interactions among modulation controls

These exploratory contrasts compare the change from the lowest to the highest level of the first control at the two endpoint settings of the second control. A nonzero mean describes interaction at those settings. Averaging across remaining factors can hide differences within the grid.

{markdown(read("mechanism_interactions"))}

## Learning rate and convergence

The target threshold was validation cross entropy ≤ {cfg['threshold']:g}. The reach rate uses all successful runs. Restricted waiting time uses the observed first crossing and charges {cfg['epochs'] + 1} epochs to runs that did not cross in {cfg['epochs']} observed epochs. The reported mean is an operational summary within this budget.

Mean restricted crossing time by multiplier was {waits}.

{markdown(convergence)}

![Threshold crossing](figures/convergence.png)

## Best tested setting and matched neutral

The lowest mean-loss setting within the tested grid was **{best_label}**. Its mean validation cross entropy was **{best['mean_loss']:.6f}** (seed SD {best['seed_sd']:.6f}), with mean validation accuracy **{best['mean_validation_accuracy']:.2%}**. On separate classifier test examples, this setting's mean accuracy was {best_test.test_accuracy.mean():.2%} and mean test cross entropy was {best_test.test_loss.mean():.6f}. The setting was ranked by validation loss.

The best setting beat its same-seed, same-noise neutral baseline in **{result['best_beats_baseline']}/{result['best_baseline_pairs']}** pairs. The mean paired change was **{result['best_mean_delta']:+.6f}**. Across all eligible nonneutral settings, **{result['modulated_beats_baseline']}/{result['modulated_baseline_pairs']}** comparisons favored modulation. Selection of the best setting from this grid introduces selection optimism.

The average change across seed-level means was {baseline_consistency.mean_delta.mean():+.6f}. Across the tested grid, {int(baseline_consistency.mean_delta.lt(0).sum())}/{len(baseline_consistency)} seeds showed a lower average loss with modulation. The count of improvements and average loss change answer different questions, since improvements and deteriorations can have different sizes.

{markdown(baseline_consistency)}

![Matched learning curves](figures/matched_learning_curves.png)

## Phase 1 inference

OLS is fit on development settings. Conventional p-values and Holm adjustment are descriptive because errors can depend across rows within training seeds. Evaluate signs and intervals jointly with residual diagnostics. HC3 adjustments address variance heterogeneity and leave seed dependence unresolved. Seed-block percentile intervals preserve matched seed rows and are exploratory with only {len(result['seeds'])} distinct seeds.

{markdown(effects)}

{interaction_note}

{markdown(intervals)}

{markdown(diagnostics)}

For extended OLS, Shapiro–Wilk p = {extended.shapiro_p:.4g}, Breusch–Pagan p = {extended.breusch_pagan_p:.4g},
and RESET p = {extended.reset_p:.4g}. The largest non-intercept VIF is {max_vif:.3f}. Use the
[residual plots](figures/extended_diagnostics.png) when interpreting these checks. Small diagnostic p-values flag
misfit under conventional assumptions, and dependence limits their calibration here.

## Phase 2 surrogate

{winner}

{markdown(hold)}

MAE and RMSE use validation cross-entropy units. R² compares surrogate prediction error with variation in measured run-level loss. The grouped holdout represents new configurations of this same benchmark. It shares the benchmark protocol and seed set and gives no direct measure of transfer to other tasks or seeds.

## Limits and conclusions

The factorial results address causal contrasts within a fixed synthetic intervention protocol. They are descriptive summaries over tested settings and seed blocks. Phase 1 model-based inference remains limited by the dependence structure and few seed blocks. Phase 2 supports relative predictive comparison on one frozen configuration holdout. The project uses static equations, a researcher-supplied gate, and a fixed training budget; it models no neurotransmitters, consciousness or emotions.

[Source tables](tables/verification.json) · [Experiment manifest](tables/experiment_manifest.json) · [Academic references](references/REFERENCES.md)
"""
    (destination / "RESEARCH_FINDINGS.md").write_text(details, encoding="utf-8")
    slides = f"""# NeuroMod presentation handoff

**Academic project** — Statistical and Machine Learning Analysis of Neuromodulation-Inspired Mechanisms in Artificial Neural Networks. Statistical Modeling (24AM5PCSML), B.M.S. College of Engineering, Department of Machine Learning.

**Headline design** — {label}. {headline} Complete team names, USNs, section, signatures and faculty fields from the course cover sheet. Obtain faculty confirmation that the generated experimental dataset is acceptable.

## Slide sequence and speaker notes

| Slide | Content to put on the slide | Graphic or table | Speaker notes |
|---|---|---|---|
| 1. Title and question | How do fixed modulation controls change classifier loss? | `diagrams/architecture.png` | Introduce Model A as the classifier and Model B as the loss surrogate. |
| 2. Inspiration and scope | Biological changes in responsiveness and learning motivate three artificial controls | `diagrams/mechanisms.png` | The analogy uses static numeric operations. The oracle gate receives feature identities from the design. |
| 3. Benchmark | 20 inputs, five informative, 15 distractors. {benchmark.get('train', 0):,} train / {benchmark.get('val', 0):,} validation / {benchmark.get('test', 0):,} test examples | `diagrams/dataset.png` | Score = 1.2x₀ − 0.9x₁ + 0.8x₂x₃ + 0.5sin(x₄) + ε. Label is 1 when positive. Independent label noise has SD 0.2. Add distractor noise after labeling. |
| 4. Model A | 20→64→32→2 MLP, batch {cfg['batch_size']}, {cfg['epochs']} epochs, SGD | `diagrams/mechanisms.png` | Hidden h = tanh(g(Wh+b)); distractors retain 1−s; SGD step is ηm with η={cfg['base_lr']}. Cross entropy uses raw logits. |
| 5. Factorial and split design | {check['configurations']} settings and seeds {', '.join(map(str, cfg['seeds']))}. Whole configurations travel together | `diagrams/workflow.png` | Classifier split separates examples. Surrogate holdout separates settings. The neutral baseline is g=1, s=0, m=1 at matched noise and seed. |
| 6. Phase 1 EDA | Examine loss distribution, Pearson and Spearman correlations | `figures/target.png`, `figures/spearman.png` | EDA for model development uses development settings. Correlation describes association; factorial comparisons identify the controlled setting changes. |
| 7. Phase 1 OLS | Simple gain, four-factor multiple OLS, then squared gain and attention × noise | `tables/coefficients.csv` | Explain coefficient sign in cross-entropy units. Show measured curvature and discuss heteroscedasticity, residual shape and multicollinearity. |
| 8. Diagnostics and bootstrap | Residual, Q–Q and spread plots; seed-block percentile intervals | `figures/extended_diagnostics.png`, `figures/extended_bootstrap.png` | Conventional p-values assume an independent error structure. Five seed blocks constrain uncertainty even with 1,000 draws. |
| 9. Phase 2 methods | Dummy, multiple models, Ridge, LASSO, polynomial and Random Forest; MI and permutation importance | `figures/feature_importance.png` | Fit preprocessing and feature selection inside CV. Optional XGBoost enters the list only when available. |
| 10. Phase 2 results | {winner} | `figures/model_comparison.png`, `figures/holdout.png` | R² is surrogate agreement with measured run losses. Report classifier accuracy separately. |
| 11. Scientific findings | Lowest tested mean loss {best['mean_loss']:.6f} at {best_label}. Matched change {result['best_mean_delta']:+.6f} | `figures/factor_response.png`, `figures/matched_learning_curves.png` | Use the findings file for actual gain curvature, attenuation by noise, convergence and seed consistency. The best setting was selected on validation and is confined to the grid. |
| 12. Limitations and SDG 9 | Five training seeds, one synthetic benchmark, oracle gate, fixed controls | `figures/final_paired_baseline.png` | SDG relevance is indirect through reproducible research. Future work tests learned gates, dynamic states and memory in separate protocols. |

## Exact Model B split and results

{markdown(counts)}

{markdown(fit[["model", "rmse_mean", "rmse_sd", "mae", "rmse", "r2"]])}

## Settings and numbers for the Phase 1 and findings slides

{markdown(pd.DataFrame([{"Factor": key, "Tested levels": ", ".join(f"{x:g}" for x in cfg[key])} for key in FACTORS]))}

The matched mean loss changes by gain were {gain_directions}. The strongest tested gate's low-to-high
noise interaction contrast was {strongest_gate["mean"]:+.6f} loss units. Mean restricted crossing times were
{waits}. The best setting outperformed its matched neutral in {result['best_beats_baseline']}/{result['best_baseline_pairs']}
seed pairs. Mean classifier test accuracy for the validation-selected setting was {best_test.test_accuracy.mean():.2%}.

{markdown(effects)}

{markdown(intervals)}

Use the [diagnostic PNG](figures/extended_diagnostics.png) to accompany the numeric tests. The coefficient
tests are conventional, and the block intervals are exploratory with few seeds.

## Optional demo

Run Streamlit locally. Choose the {label} design, open Neural Modulation Simulator, select a tested gain, gate, multiplier and noise, then choose a measured training seed. Explain the distinction between the measured loss and the surrogate estimate. In Performance Predictor, a joint-support check blocks extrapolated configurations.

## Source material

[Research findings and precise effects](RESEARCH_FINDINGS.md) · [Project explanation](PROJECT_EXPLANATION.md) · [Data dictionary](DATA_DICTIONARY.md) · [Checklist](AAT_REQUIREMENTS_CHECKLIST.md) · [Viva questions](VIVA_QUESTIONS.md) · [Verified references](references/REFERENCES.md)
"""
    (destination / "PRESENTATION_HANDOFF.md").write_text(slides, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("presentation_assets"))
    arguments = parser.parse_args()
    export(arguments.root, arguments.output)
