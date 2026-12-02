"""Group-aware tuning, feature selection and frozen holdout evaluation."""
from functools import partial
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from .config import FACTORS
from .eda import TARGET, plt, save
from .schema import atomic_path, write_csv, write_json
from .statistics import matrix

MI = partial(mutual_info_regression, random_state=411)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


class Terms(TransformerMixin, BaseEstimator):
    def __init__(self, kind="Extended"):
        self.kind = kind

    def fit(self, X, y=None):
        self.centers_ = X.mean()
        return self

    def transform(self, X):
        return matrix(X, self.kind, self.centers_).drop(columns="const")


def metrics(actual, predicted):
    return dict(mae=mean_absolute_error(actual, predicted),
                rmse=np.sqrt(mean_squared_error(actual, predicted)),
                r2=r2_score(actual, predicted, force_finite=False) if len(actual) > 1 else np.nan)


def configuration_permutation(estimator, x, y, groups, repeats=12):
    """Shuffle factor values across settings and assign each value to all seed replicates."""
    group_ids = np.asarray(groups)
    codes, _ = pd.factorize(group_ids, sort=True)
    settings = x.groupby(group_ids, sort=True).first()
    base = np.sqrt(mean_squared_error(y, estimator.predict(x)))
    rng = np.random.default_rng(411)
    importance = {}
    for factor in FACTORS:
        varied = x.copy()
        increases = []
        for _ in range(repeats):
            varied[factor] = rng.permutation(settings[factor].to_numpy())[codes]
            increases.append(np.sqrt(mean_squared_error(y, estimator.predict(varied))) - base)
        importance[factor] = float(np.mean(increases))
    return importance


def candidates():
    alphas = [.01, .1, 1, 10, 100]
    ridge = {"model__alpha": alphas}
    models = [
        ("Dummy", [], DummyRegressor(), {}),
        ("Simple", [("terms", Terms("Simple"))], LinearRegression(), {}),
        ("Multiple", [], LinearRegression(), {}),
        ("Ridge", [("scale", StandardScaler())], Ridge(), ridge),
        ("LASSO", [("scale", StandardScaler())], Lasso(max_iter=20000),
         {"model__alpha": [.0001, .001, .01, .1]}),
        ("Selected Ridge", [("select", SelectKBest(MI)), ("scale", StandardScaler())], Ridge(),
         dict(ridge, select__k=[1, 2, 3])),
        ("Extended", [("terms", Terms())], LinearRegression(), {}),
        ("Polynomial", [("polynomial", PolynomialFeatures(2, include_bias=False))], LinearRegression(), {}),
        ("Random Forest", [], RandomForestRegressor(random_state=411, n_jobs=1),
         {"model__n_estimators": [100, 300], "model__max_depth": [3, 6, None], "model__min_samples_leaf": [2, 5]})
    ]
    try:
        from xgboost import XGBRegressor
    except (ImportError, OSError):
        logging.info("XGBoost unavailable; optional model skipped")
    else:
        models.append(("XGBoost", [], XGBRegressor(random_state=411, n_jobs=1, subsample=.8, colsample_bytree=1),
                       {"model__n_estimators": [100, 300], "model__max_depth": [2, 4],
                        "model__learning_rate": [.03, .1]}))
    return models


@threadpool_limits.wrap(limits=1)
def compare(root, profile, train, holdout, folds):
    x, y = train[list(FACTORS)], train[TARGET]
    tables = root / "tables"
    cv_rows, fold_rows, fitted = [], [], {}
    for name, steps, model, grid in candidates():
        logging.info("Tuning %s on grouped folds", name)
        search = GridSearchCV(Pipeline([*steps, ("model", model)]), grid, cv=folds,
                              scoring=SCORING, refit="rmse", error_score="raise", n_jobs=1)
        search.fit(x, y)
        fitted[name] = search.best_estimator_
        result, idx = search.cv_results_, search.best_index_
        row = dict(model=name, parameters=str(search.best_params_))
        for metric in SCORING:
            sign = 1 if metric == "r2" else -1
            row[metric + "_mean"] = sign * result[f"mean_test_{metric}"][idx]
            row[metric + "_sd"] = result[f"std_test_{metric}"][idx]
        cv_rows.append(row)
        for i in range(len(folds)):
            fold_rows.append(dict(model=name, fold=i, **{
                metric: (1 if metric == "r2" else -1) * result[f"split{i}_test_{metric}"][idx]
                for metric in SCORING}))
    lowest = min(row["rmse_mean"] for row in cv_rows)
    winner = next(row for row in cv_rows if row["rmse_mean"] <= lowest * 1.01)
    name = winner["model"]
    metadata = dict(model=name, profile=profile, train_runs=len(train), holdout_runs=len(holdout),
                    cv_rmse=winner["rmse_mean"], selection="Within 1% of best CV RMSE, prefer simpler models",
                    observed_grid=x.drop_duplicates().to_dict(orient="records"))
    write_csv(tables / "cv_metrics.csv", pd.DataFrame(cv_rows))
    write_csv(tables / "cv_folds.csv", pd.DataFrame(fold_rows))
    with atomic_path(root / "models" / "winner.joblib") as destination:
        joblib.dump(fitted[name], destination)
    write_json(root / "models" / "metadata.json", metadata)

    # Estimate permutation importance using models selected on each outer fold's training partition.
    perm_rows = []
    steps, model, grid = next((s, m, g) for n, s, m, g in candidates() if n == name)
    for number, (fit, val) in enumerate(folds):
        groups = train.iloc[fit].config_id
        from sklearn.model_selection import GroupKFold

        inner = GroupKFold(min(4, groups.nunique()))
        search = GridSearchCV(Pipeline([*steps, ("model", model)]), grid, cv=inner,
                              scoring=SCORING["rmse"], n_jobs=1, error_score="raise")
        search.fit(x.iloc[fit], y.iloc[fit], groups=groups)
        permutation = configuration_permutation(search.best_estimator_, x.iloc[val], y.iloc[val],
                                                train.iloc[val].config_id)
        perm_rows.extend(dict(fold=number, factor=factor, rmse_increase=value)
                         for factor, value in permutation.items())
    write_csv(tables / "permutation_importance.csv", pd.DataFrame(perm_rows))
    lasso = fitted["LASSO"].named_steps["model"].coef_
    write_csv(tables / "feature_selection.csv", pd.DataFrame(
        dict(factor=FACTORS, mutual_information=MI(x, y), scaled_lasso_coefficient=lasso,
             lasso_selected=lasso != 0)))

    hx, hy = holdout[list(FACTORS)], holdout[TARGET]
    scores, predictions, noise_scores = [], [], []
    for key, estimator in fitted.items():
        predicted = estimator.predict(hx)
        scores.append(dict(model=key, **metrics(hy, predicted)))
        frame = holdout[["run_id", "config_id", "noise_std", TARGET]].assign(model=key, predicted=predicted)
        predictions.append(frame)
        for noise, group in frame.groupby("noise_std"):
            noise_scores.append(dict(model=key, noise_std=noise, n=len(group),
                                     **metrics(group[TARGET], group.predicted)))
    write_csv(tables / "holdout_metrics.csv", pd.DataFrame(scores))
    write_csv(tables / "holdout_predictions.csv", pd.concat(predictions))
    write_csv(tables / "holdout_by_noise.csv", pd.DataFrame(noise_scores))
    predicted = fitted[name].predict(hx)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(hy, predicted, s=13)
    interval = [min(hy.min(), predicted.min()), max(hy.max(), predicted.max())]
    axes[0].plot(interval, interval, color="black")
    axes[0].set(xlabel="Observed cross entropy", ylabel="Predicted cross entropy")
    axes[1].hist(hy - predicted, bins="auto")
    axes[1].set(xlabel="Observed minus predicted cross entropy", ylabel="Runs")
    save(root, "holdout", fig)
