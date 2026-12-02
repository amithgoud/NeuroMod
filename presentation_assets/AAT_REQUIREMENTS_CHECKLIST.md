# AAT requirements checklist

| Requirement | Implementation | Presentation evidence | Status |
|---|---|---|---|
| Cover, dataset, SDG and student details | Profile Markdown report with editable fields | [Handoff](PRESENTATION_HANDOFF.md) | Template complete; team details and approval pending |
| Phase 1 problem definition | Model A performance under controlled factors | [Project explanation](PROJECT_EXPLANATION.md) | Complete |
| Dataset description and justification | Seeded benchmark and experiment journal | [Data dictionary](DATA_DICTIONARY.md) | Technical complete; faculty acceptance to confirm |
| EDA and descriptive statistics | Development-only summaries, dispersions and pair plots | `tables/descriptive.csv`, `figures/target.png` | Complete |
| Correlations | Pearson and Spearman | `figures/pearson.png`, `figures/spearman.png` | Complete |
| Simple and multiple linear regression | Statsmodels OLS on development data | `tables/coefficients.csv` | Complete |
| Extended effects | Gain squared and centered attention × noise | `tables/coefficients.csv`, `tables/gain_curvature.csv` | Complete |
| Hypothesis and assumption tests | Conventional and Holm p-values, RESET, Q–Q, Shapiro, Breusch–Pagan, HC3 and VIF | `tables/diagnostics.csv`, `figures/extended_diagnostics.png` | Complete with dependence caveat |
| Estimator validation | 1,000 seed-block samples on headline design | `tables/bootstrap_intervals.csv`, `figures/extended_bootstrap.png` | Complete with five-seed limitation |
| Phase 2 feature selection and regularization | Mutual information, selected Ridge, scaled Ridge and LASSO | `tables/feature_selection.csv`, `tables/cv_metrics.csv` | Complete |
| Nonlinear regressors | Degree-2 polynomial and Random Forest | `tables/cv_metrics.csv` | Complete |
| Optional XGBoost | Enabled when installed | Model list in CV table | Check headline results for availability |
| Tuning and comparison | Configuration holdout and grouped development folds | `tables/holdout_metrics.csv`, `figures/model_comparison.png` | Complete |
| Feature importance | Permutation importance on grouped validation folds | `figures/feature_importance.png` | Complete |
| Final model and interpretation | CV selection, frozen holdout scores, applicability boundaries | [Research findings](RESEARCH_FINDINGS.md) | Complete |
| SDG justification and team slides | Indirect SDG 9 link, slide instructions and sources | [Handoff](PRESENTATION_HANDOFF.md) | Handoff complete; team assembles slides |
