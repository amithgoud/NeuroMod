"""Generate the AAT report from saved experimental artifacts."""
import json
from pathlib import Path

import pandas as pd

from .schema import atomic_path

SECTIONS = (
    ("Phase 1", (
        ("Problem identification", ()),
        ("Dataset selection", ("audit.json", "condition_counts.csv")),
        ("Exploratory data analysis", ("descriptive.csv", "pearson.csv", "spearman.csv")),
        ("Simple linear regression", ("coefficients.csv",)),
        ("Multiple and extended linear regression", ("ols_summary.csv",)),
        ("Regression assumption testing", ("diagnostics.csv",)),
        ("Estimator validation", ("bootstrap_intervals.csv",)),
        ("Phase results", ("factor_contrasts.csv", "gain_curvature.csv", "attention_noise_did.csv",
                           "mechanism_interactions.csv", "convergence_by_multiplier.csv",
                           "best_matched_baseline.csv", "baseline_consistency.csv")))),
    ("Phase 2", (
        ("Feature selection", ("feature_selection.csv", "permutation_importance.csv")),
        ("Regularization", ()),
        ("Machine learning development", ()),
        ("Model evaluation", ("cv_metrics.csv",)),
        ("Comparative analysis", ("holdout_metrics.csv", "holdout_by_noise.csv")),
        ("Final model selection", ()),
        ("Real-world interpretation", ()))))


def report(root: Path, profile: str):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["profile"] != profile:
        raise ValueError("Profile does not match experiment artifacts")
    sections = Path(__file__).with_name("report_context.json")
    context = json.loads(sections.read_text(encoding="utf-8"))
    metadata_path = root / "models" / "metadata.json"
    status_path = root / "tables" / "analysis_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))["status"] if status_path.exists() else "Analysis pending."
    label = manifest["config"].get("design_label", profile)
    cfg = manifest["config"]
    lines = [context["Cover"], f"Design **{label}**. {status}",
             "Full-design results are pending in this report." if label != "full" else "",
             f"The benchmark uses {cfg['examples']:,} examples and {cfg['epochs']} epochs per run. "
             f"The five-seed reduced grid retains the neutral baseline at both tested noise levels."
             if label == "reduced" else "",
             "## Index", "Phase 1 · Phase 2 · Final results and SDG · Reproducibility and references."
             " Add page numbers after export."]
    for title, subsections in SECTIONS:
        lines.append(f"## {title}")
        for heading, files in subsections:
            lines.extend((f"### {heading}", context.get(heading, "")))
            for file in files:
                path = root / "tables" / file
                if path.is_file():
                    lines.append(f"[{file}](tables/{file})")
            for name in context.get("Figures", {}).get(heading, []):
                if (root / "figures" / (name + ".png")).is_file():
                    lines.append(f"![{name.replace('_', ' ')}](figures/{name}.png)")
            if heading == "Phase results" and status == "Completed":
                coefficients = indexed_table(root / "tables/coefficients.csv")
                bootstrap = indexed_table(root / "tables/bootstrap_intervals.csv")
                for key in [("Simple", "gain"), ("Extended", "gain_squared"), ("Extended", "attention_noise")]:
                    if key in coefficients.index:
                        row = coefficients.loc[key]
                        lines.append(f"**{key[0]} / {key[1]}** estimated effect {row.coefficient:.5g} "
                                     f"(conventional 95% CI {row.lower:.5g} to {row.upper:.5g}, "
                                     f"two-sided p = {row.p:.4g}).")
                    if key in bootstrap.index:
                        interval = bootstrap.loc[key]
                        lines.append(f"Exploratory seed-block interval for {key[1]} runs from "
                                     f"{interval.lower:.5g} to {interval.upper:.5g}.")
                pairs_path = root / "tables/paired_baseline.csv"
                pairs = pd.read_csv(pairs_path)
                if not pairs.empty:
                    lines.append(f"Development EDA includes {len(pairs)} same-seed, same-noise contrasts "
                                 "where the neutral configuration was also assigned to development. "
                                 "The linked table shows individual contrasts, including zero for the neutral runs.")
            if heading == "Final model selection" and status == "Completed":
                model = json.loads(metadata_path.read_text(encoding="utf-8"))
                holdout = pd.read_csv(root / "tables/holdout_metrics.csv").set_index("model")
                results = holdout.loc[model["model"]]
                lines.append(f"**{model['model']}** was selected with grouped CV RMSE {model['cv_rmse']:.6g}. "
                             f"On {model['holdout_runs']} unseen-configuration runs, MAE was {results.mae:.6g}, "
                             f"RMSE was {results.rmse:.6g}, and R² was {results.r2:.6g}.")
                lines.append(f"On that same holdout, RMSE was {holdout.loc['Dummy', 'rmse']:.6g} for the "
                             f"mean-only baseline, {holdout.loc['Multiple', 'rmse']:.6g} for multiple linear "
                             f"regression, and {holdout.loc['Random Forest', 'rmse']:.6g} for Random Forest. "
                             "These comparisons describe one frozen holdout split.")
    lines.extend([context["Conclusion"], "## Reproducibility and references",
                  f"Data seed {manifest['data_seed']}. [Experiment manifest](manifest.json).",
                  f"Run `python -m neuromod.cli experiment --config configs/{label}.yaml --resume --output-dir {root.as_posix()}`, "
                  f"then `python -m neuromod.cli analyze --profile {profile} --output-dir {root.as_posix()}` and "
                  f"`python -m neuromod.cli report --profile {profile} --output-dir {root.as_posix()}`.",
                  context["References"]])
    if status == "Completed" and (root / "tables/attention_contrast_summary.csv").is_file():
        start = lines.index("## Reproducibility and references")
        contrasts = pd.read_csv(root / "tables/attention_contrast_summary.csv")
        text = ["### Matched attention contrasts",
                "After surrogate selection, compare each positive suppression with zero suppression at the "
                "same gain, multiplier, noise and seed. Negative values indicate lower loss. The SD describes "
                "variation across seed averages.",
                "[Attention contrast table](tables/attention_contrast_summary.csv) · "
                "[All matched baseline contrasts](tables/final_paired_baseline.csv)"]
        for row in contrasts.itertuples():
            text.append(f"At noise SD {row.noise_std:g} and suppression {row.attention_suppression:g}, "
                        f"mean loss change was {row.mean_loss_change:+.5f} "
                        f"(seed SD {row.seed_sd:.5f}, {row.seed_count} seeds).")
        if (root / "figures/final_paired_baseline.png").is_file():
            text.append("![Final matched baseline comparisons](figures/final_paired_baseline.png)")
        lines[start:start] = text
    with atomic_path(root / "report.md") as output:
        output.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def indexed_table(path: Path):
    try:
        return pd.read_csv(path).set_index(["model", "term"])
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()
