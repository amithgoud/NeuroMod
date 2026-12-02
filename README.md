# NeuroMod

NeuroMod measures how static modulation changes a synthetic-task classifier, then predicts final validation cross entropy on unseen configurations. See [the specification](NeuroMod_Project_Specification.md) and [implementation plan](PLAN.md).

## Results gallery

The full experiment completed **960 runs across 192 configurations** with zero failures. Random Forest achieved a holdout RMSE of **0.00962** on 39 unseen configurations.

| Experimental workflow | Measured effect of gain and suppression |
|---|---|
| ![Benchmark, classifier, measured runs and surrogate](presentation_assets/diagrams/architecture.png) | ![Validation loss by gain and suppression across noise levels](presentation_assets/figures/factor_response.png) |

| Matched classifier learning curves | Surrogate model comparison |
|---|---|
| ![Validation loss by epoch for the best setting and matched neutral](presentation_assets/figures/matched_learning_curves.png) | ![Grouped CV and holdout RMSE for each surrogate](presentation_assets/figures/model_comparison.png) |

Browse the [presentation figures](presentation_assets/figures), [diagrams](presentation_assets/diagrams), and experiment plots for [smoke](presentation_assets/experiment_figures/smoke), [pilot](presentation_assets/experiment_figures/pilot), [reduced](presentation_assets/experiment_figures/reduced), and [full](presentation_assets/experiment_figures/full). The [research findings](presentation_assets/RESEARCH_FINDINGS.md) explain the results and their limitations.

## Quickstart

From the repository root with Python 3.12 for the pinned Windows CPU environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m neuromod.cli experiment --config configs/smoke.yaml
python -m neuromod.cli analyze --profile smoke
python -m neuromod.cli report --profile smoke
```

For POSIX shells, activate with `source .venv/bin/activate`. For Python 3.11 or a platform with different wheel availability, use `pip install -e '.[dev]'` in place of the two installation commands. Use `pip install -e '.[dev,boost]'` for optional XGBoost. The core benchmark requires no external data or internet after package installation.

## Scientific workflow

```text
python -m neuromod.cli experiment --config configs/pilot.yaml --resume
python -m neuromod.cli experiment --config configs/full.yaml --resume
python -m neuromod.cli analyze --profile full
python -m neuromod.cli report --profile full
streamlit run app.py
```

For the presentation handoff, after the experiment, analysis and report complete, run:

```text
python -m neuromod.verification artifacts/full
python -m neuromod.handoff artifacts/full
python -m streamlit run app.py
```

To verify other completed designs, pass their artifact directories to `neuromod.verification`. If only reduced results are available, verify and export from `artifacts/reduced`. Select the matching design in Streamlit. The simulator's optional training demo runs separately from the experiment. Use local, trusted model files.

Review pilot failures and timing before starting the full run. The full profile targets 192 configurations × five seeds. Each command accepts `--output-dir` for the profile directory. Retain the entire artifact directory for reproducibility. Resume reconstructs CSVs from atomic journals, including failed attempts. If interrupted and the process has exited, remove its stale `.running` file before resuming. Start a fresh artifact directory if the configuration, code or manifest environment changes. Use the Streamlit predictor only with trusted, locally generated joblib files.

## Reduced factorial

The CPU pilot completed 108 runs without failures. The recorded training duration totaled 51.01 seconds, a mean of 0.472 seconds per ten-epoch run. Scaling this by epochs and run count gives roughly 23 minutes of training for the full grid, before analysis and artifact overhead. The reduced grid keeps the 6,000 examples, 30 epochs and five matched seeds. It crosses three gains with two levels each of suppression, learning multiplier and noise, giving 24 configurations and 120 runs. This includes a neutral baseline at both noise levels, supports gain curvature and the suppression × noise interaction, and restricts conclusions to the selected settings.

```text
python -m neuromod.cli experiment --config configs/reduced.yaml --resume
python -m neuromod.cli analyze --profile full --output-dir artifacts/reduced
python -m neuromod.cli report --profile full --output-dir artifacts/reduced
```

These commands use the full training protocol with a reduced factor grid. The manifest and report record the reduced design, and Streamlit lists it separately. CUDA is optional and was not exercised in this CPU verification.

The benchmark split is saved in `benchmark_splits.csv`. Model A test metrics are saved separately. Model B split and fold assignments are saved in `splits.csv`. Regression selection uses development folds, followed by frozen model evaluation on held-out configurations. Smoke validates the pipeline with a deliberately tiny grid and skips inferential statistics and model tuning.

See [AAT report guide](docs/aat_report.md), [presentation outline](docs/presentation_outline.md) and [research background](docs/research_background.md). The student should confirm faculty acceptance of the generated dataset.

## Verification on 2 December 2026

Windows CPU, Python 3.12.16, with the pinned packages on the import path. The final `python -m pytest -q` run returned `12 passed in 16.68s`.

| Workflow | Observed result |
|---|---|
| Smoke experiment, analysis and report commands in Quickstart | 16 successful runs, 32 epoch rows, eight EDA figures and a smoke report |
| Pilot experiment command in Scientific workflow | 108 successful runs and zero failures |
| `python -m neuromod.cli analyze --profile pilot --bootstrap 100`, then `python -m neuromod.cli report --profile pilot` | Both AAT analysis phases completed |
| Three Reduced factorial commands above | 120 successful runs, 3,600 epoch rows, 1,000 seed-block draws per fitted OLS specification, and a generated report |
| Streamlit AppTest | Verified no-data guidance, smoke experiment display, reduced Phase 1 and Phase 2 tables, and both predictor outputs |
| Reduced artifact readback | Final validation targets matched epoch 30, configuration groups stayed intact, and the saved model reproduced holdout predictions |

The reduced experiment recorded 164.51 training seconds across the 120 runs. Random Forest was selected with grouped CV RMSE 0.02385. On the five held-out configurations (25 runs), it achieved MAE 0.02607, RMSE 0.03351 and R² 0.77524. Its generated report and holdout comparison are in `artifacts/reduced/report.md` and `artifacts/reduced/tables/holdout_metrics.csv`. XGBoost was unavailable in this environment and skipped.

The presentation audit completed the original 960-run experiment with zero failures. The final suite passed 12 tests, and all seven Streamlit pages passed interaction checks. See [presentation readiness](PRESENTATION_READINESS.md), [repository audit](docs/repository_audit.md) and the [presentation handoff](presentation_assets/PRESENTATION_HANDOFF.md) for the verified full results.
