# NeuroMod presentation readiness

## Completed requirements

- Model A implements hidden gain, a static oracle distractor gate and an SGD learning-rate multiplier on a seeded synthetic benchmark.
- Phase 1 includes development EDA, correlations, simple, multiple and extended OLS, VIF, residual diagnostics and a seed-block bootstrap.
- Phase 2 includes grouped tuning, scaled Ridge and LASSO, mutual information, selected Ridge, polynomial regression, Random Forest and an independent configuration holdout.
- The dashboard includes all seven research pages, measured curves, a gated surrogate predictor and an optional training demo.
- The handoff contains editable Markdown, evidence tables, figures, diagrams, viva questions and verified academic references.

## Remaining requirements

The original factorial experiment and both analysis phases are complete. XGBoost is optional and was unavailable in the tested environment. The team still needs to assemble the slides and complete the course cover sheet.

## Verified experiment results

| Design | Configurations | Successful runs | Failed | Curve rows | Classifier test rows |
|---|---:|---:|---:|---:|---:|
| Smoke | 8 | 16 | 0 | 32 | 16 |
| Pilot | 36 | 108 | 0 | 1,080 | 108 |
| Reduced | 24 | 120 | 0 | 3,600 | 120 |
| Full | 192 | 960 | 0 | 28,800 | 960 |

The full run recorded 1,261.49 seconds of classifier training. Model B used 153 development configurations (765 runs) and 39 holdout configurations (195 runs). Grouped CV selected Random Forest with RMSE 0.012752. Its frozen holdout MAE was 0.005639, RMSE 0.009623 and R² 0.986213. Multiple OLS and degree-2 polynomial regression scored 0.042286 and 0.030105 holdout RMSE, respectively. Model B predicts classifier loss. Its R² is separate from classification accuracy.

## Scientific findings and limitations

- **Gain was nonlinear.** Matched mean loss changed by −0.12569 from gain 0.5 to 1, by −0.03778 from 1 to 1.5, and by +0.00917 from 1.5 to 2. All five seed means agreed on the direction of each step.
- **Oracle suppression helped on this benchmark.** At suppression 0.9, loss fell by 0.04626 at noise SD 0 and by 0.05173 at noise SD 0.3. The extra reduction at the higher noise level was 0.00548, with seed SD 0.00508.
- **Larger learning-rate multipliers reached the threshold sooner.** The mean crossing epochs for multipliers 0.5, 1 and 1.5 were 3.98, 2.27 and 1.71. Every run reached the preset threshold of 0.4.
- **The best setting beat the matched neutral in 5/5 seeds.** Gain 2, suppression 0.9, multiplier 0.5 and noise SD 0 achieved mean validation loss 0.130660, a matched improvement of 0.064754, and mean classifier test accuracy 94.75%. Across all nonneutral settings, 513 of 940 comparisons favored modulation, while four of five seeds had higher mean loss across settings.

See [research findings](presentation_assets/RESEARCH_FINDINGS.md) for the complete effects and uncertainty. Conclusions apply to the specified synthetic benchmark, fixed budget and matched seeds. The gate uses designer-supplied feature roles. Conventional OLS tests and the five-seed bootstrap have limited inferential strength. The experiment uses matched train and validation noise. Unexpected corruption and external tasks require separate evaluation.

## Verification and dashboard

The full unit test suite returned `12 passed in 16.68s` on Windows CPU. Verification checks passed for all four designs, cross-referencing journals, CSVs, holdout assignments, metrics and the locally fitted pipeline. All seven Streamlit pages passed AppTest on the full and reduced designs. The opt-in training demo, predictor and missing-artifact states passed, and the app's localhost health endpoint returned HTTP 200.

From the repository root, after installing the requirements:

```text
python -m pytest -q
python -m streamlit run app.py
```

Choose the design in the sidebar. Open **Neural Modulation Simulator** to view a measured run and its same-seed neutral curve. Open **Performance Predictor** to enter continuous settings and check development support.

## Presentation files and human confirmation

Start with the [presentation handoff](presentation_assets/PRESENTATION_HANDOFF.md) and [AAT checklist](presentation_assets/AAT_REQUIREMENTS_CHECKLIST.md). Diagrams, figures and exact numerical summaries are stored under `presentation_assets/`. The full AAT report is at `artifacts/full/report.md`. The [repository audit](docs/repository_audit.md) records the fixes and remaining scientific boundaries.

Confirm faculty acceptance of the synthetic dataset. Fill in names, USNs, section, signatures and faculty fields on the course cover sheet. The team member responsible for slides can use the handoff as the source.
