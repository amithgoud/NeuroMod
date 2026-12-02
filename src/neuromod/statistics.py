"""Grouped analysis and descriptive OLS with seed-block sensitivity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import FACTORS, design
from .eda import TARGET, describe, final_contrasts, plt, save
from .schema import write_csv, write_json


def partition(frame):
    groups = frame.config_id
    if groups.nunique() < 4:
        raise ValueError("At least four usable configurations are needed")
    train, hold = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=444).split(frame, groups=groups))
    train_groups = groups.iloc[train]
    folds = list(GroupKFold(min(5, train_groups.nunique())).split(frame.iloc[train], groups=train_groups))
    return train, hold, folds


def matrix(frame, name, centers):
    if name == "Simple":
        return sm.add_constant(frame[["gain"]], has_constant="add").astype(float)
    result = frame[list(FACTORS)].astype(float).copy()
    if name == "Extended":
        result["gain_squared"] = (result.gain - centers.gain) ** 2
        result["attention_noise"] = ((result.attention_suppression - centers.attention_suppression)
                                     * (result.noise_std - centers.noise_std))
    return sm.add_constant(result, has_constant="add")


def phase_one(root, train, repeats):
    tables = root / "tables"
    coefficients, diagnostics, summaries, draws = [], [], [], []
    rng = np.random.default_rng(441)
    blocks = [np.flatnonzero(train.seed.to_numpy() == seed) for seed in sorted(train.seed.unique())]
    centers = train[list(FACTORS)].mean()
    for name in ("Simple", "Multiple", "Extended"):
        x = matrix(train, name, centers)
        y = train[TARGET]
        rank = np.linalg.matrix_rank(x)
        if rank < x.shape[1] or len(x) <= x.shape[1] + 1:
            diagnostics.append(dict(model=name, status="Skipped: insufficient residual degrees of freedom or rank"))
            continue
        fit = sm.OLS(y, x).fit()
        hc3 = fit.get_robustcov_results(cov_type="HC3")
        ci = fit.conf_int()
        summaries.append(dict(model=name, n=int(fit.nobs), r2=fit.rsquared, adjusted_r2=fit.rsquared_adj,
                              f_statistic=fit.fvalue, condition_number=fit.condition_number))
        for i, term in enumerate(x):
            coefficients.append(dict(model=name, term=term, coefficient=fit.params[term],
                                     se=fit.bse[term], lower=ci.loc[term, 0], upper=ci.loc[term, 1],
                                     p=fit.pvalues[term], hc3_se=hc3.bse[i],
                                     vif=variance_inflation_factor(x.to_numpy(), i) if i else np.nan))
        diagnostic = dict(model=name, status="Descriptive; repeated seeds/configurations",
                          shapiro_p=shapiro(fit.resid).pvalue,
                          breusch_pagan_p=het_breuschpagan(fit.resid, x)[1], seed_blocks=len(blocks))
        try:
            diagnostic["reset_p"] = float(linear_reset(fit, power=2).pvalue)
        except (ValueError, np.linalg.LinAlgError):
            diagnostic["reset_p"] = np.nan
        failures = 0
        for replicate in range(repeats):
            indices = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
            sample = x.iloc[indices]
            if np.linalg.matrix_rank(sample) < x.shape[1]:
                failures += 1
                continue
            params = sm.OLS(y.iloc[indices], sample).fit().params
            draws.extend(dict(model=name, replicate=replicate, term=term, coefficient=value)
                         for term, value in params.items())
        diagnostics.append(dict(diagnostic, bootstrap_failures=failures, bootstrap_requested=repeats))

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].scatter(fit.fittedvalues, fit.resid, s=9)
        axes[0].axhline(0, color="black")
        axes[0].set(xlabel="Fitted cross entropy", ylabel="Residual")
        sm.qqplot(fit.resid, line="s", ax=axes[1])
        axes[2].scatter(fit.fittedvalues, np.sqrt(np.abs(fit.resid)), s=9)
        axes[2].set(xlabel="Fitted cross entropy", ylabel="Square root of absolute residual")
        save(root, name.lower() + "_diagnostics", fig)
        terms = list(x.columns[1:])
        fig, axes = plt.subplots(1, len(terms), squeeze=False, figsize=(3 * len(terms), 3))
        for term, ax in zip(terms, axes.flat):
            ax.scatter(x[term], fit.resid + fit.params[term] * x[term], s=8)
            ax.set(xlabel=term, ylabel="Component + residual")
        save(root, name.lower() + "_partial_residuals", fig)

    coefficient_frame = pd.DataFrame(coefficients)
    if not coefficient_frame.empty:
        planned = ((coefficient_frame.model == "Simple") & (coefficient_frame.term == "gain")
                   | (coefficient_frame.model == "Extended") & coefficient_frame.term.isin(["gain_squared", "attention_noise"]))
        if planned.any():
            coefficient_frame.loc[planned, "holm_p"] = multipletests(coefficient_frame.loc[planned, "p"], method="holm")[1]
    write_csv(tables / "coefficients.csv", coefficient_frame)
    write_csv(tables / "ols_summary.csv", pd.DataFrame(summaries))
    write_csv(tables / "diagnostics.csv", pd.DataFrame(diagnostics))
    if draws:
        frame = pd.DataFrame(draws)
        write_csv(tables / "bootstrap_draws.csv", frame)
        summary = frame.groupby(["model", "term"]).coefficient.quantile([.025, .5, .975]).unstack()
        summary.columns = ["lower", "median", "upper"]
        write_csv(tables / "bootstrap_intervals.csv", summary.reset_index())
        for name, group in frame.groupby("model"):
            axes = group.hist(column="coefficient", by="term", sharex=False, figsize=(10, 6))
            save(root, name.lower() + "_bootstrap", np.asarray(axes).flat[0].figure)


def analyze(root: Path, profile: str, repeats: int):
    if repeats < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(root / "runs.csv")
    if manifest["config"]["profile"] != profile or set(runs.profile) != {profile}:
        raise ValueError("Profile does not match experiment artifacts")
    expected = {r["run_id"] for r in design(manifest["config"])}
    if set(runs.run_id) != expected or runs.run_id.duplicated().any():
        raise ValueError("Finalize all runs before analysis; missing or duplicate run IDs")
    valid = runs.loc[runs.status.eq("success") & np.isfinite(runs[TARGET])].reset_index(drop=True)
    curves = pd.read_csv(root / "curves.csv")
    if valid.config_id.nunique() < 4:
        describe(root, runs, valid.iloc[:0], curves)
        raise ValueError("Too few usable configurations; see tables/audit.json")
    train, hold, folds = partition(valid)
    assignments = runs[["run_id", "config_id"]].copy()
    assignments["split"] = "excluded"
    assignments.loc[assignments.run_id.isin(valid.iloc[train].run_id), "split"] = "train"
    assignments.loc[assignments.run_id.isin(valid.iloc[hold].run_id), "split"] = "holdout"
    for i, (_, val) in enumerate(folds):
        assignments.loc[assignments.run_id.isin(valid.iloc[train].iloc[val].run_id), "cv_validation_fold"] = i
    write_csv(root / "splits.csv", assignments)
    training, held = valid.iloc[train], valid.iloc[hold]
    describe(root, runs, training, curves)
    if profile == "smoke":
        write_json(root / "tables" / "analysis_status.json",
                   {"status": "Smoke verified training, grouped splitting and EDA. Regression inference and tuning skipped for the tiny grid and constant multiplier."})
        return
    phase_one(root, training, repeats)
    from .regression import compare
    from .findings import summarize

    compare(root, manifest["config"].get("design_label", profile), training, held, folds)
    final_contrasts(root, valid)
    summarize(root)
    write_json(root / "tables" / "analysis_status.json", {"status": "Completed", "bootstrap_repeats": repeats})
