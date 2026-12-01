# NeuroMod — Complete Research and Implementation Specification

**Academic title:** Statistical and Machine Learning Analysis of Neuromodulation-Inspired Mechanisms in Artificial Neural Networks  
**Course:** Statistical Modeling (24AM5PCSML), B.M.S. College of Engineering, Department of Machine Learning  
**Purpose:** AAT submission and foundational experiment for a longer-term brain-inspired adaptive AI research program.  
**Status:** Proposed design, not completed research. No performance claims have been experimentally established.

## 1. Instructions to the AI coding agent

Treat this document as the implementation contract. Build a runnable repository, not merely a tutorial, notebook outline, mock dashboard, or collection of disconnected snippets. Inspect existing files before editing; preserve unrelated work. Implement the core milestones in order, run tests and a smoke experiment, and document exact commands and observed outcomes. Never invent experimental measurements, citations, successful test runs, or model performance. If full experiments are too expensive, provide working scripts and clearly label the smaller completed run. Do not silently replace the experiment with a downloaded tabular regression dataset. Ask for clarification only when a blocking decision cannot be resolved from this specification. Prefer simple, reproducible implementations over unnecessary architectural complexity.

The user should be able to give this file to a fresh coding agent without any prior conversation. The original AAT PDF is summarized in Section 3. Faculty acceptance of a self-generated experimental dataset must be confirmed by the student; it is not established by the PDF. The implementation defaults below are proposed engineering decisions, not faculty mandates.

## 2. Research context and biological motivation

The long-term project investigates AI architectures with multiple interacting processing modules and persistent internal state variables that influence information processing, learning, memory and responses. Biological inspiration comes from the fact that neural circuits are not static input-output mappings: their responsiveness and plasticity can be influenced by neuromodulatory systems, context and prior activity. Dopamine participates in reward learning and movement; acetylcholine participates in attention and memory; norepinephrine participates in arousal and responsiveness; serotonin has diverse regulatory functions. These systems overlap and cannot be reduced to one chemical per emotion or computational operation.

NeuroMod is a deliberately limited first experiment. It studies mathematical analogues of modulation, not actual brain chemistry, consciousness, emotions, or a validated biological simulation. Existing neural networks already use attention, gating, adaptive optimizers and other dynamic mechanisms. Static gain, input gating and learning-rate changes are established ideas, not claimed novel inventions. The contribution of this student project is a controlled comparative investigation of their effects and interactions, with reproducible statistical analysis.

A motivating analogy: the same information may be processed differently under different internal conditions. In an artificial network, a state parameter can change the response to a fixed input, or change how weights are updated during training. We want to quantify when these changes help, hurt, or have negligible effects.

## 3. Academic requirements from the supplied AAT PDF

Source: `AAT SML.pdf`, pages 1–5, academic year 2026–2027, session September–December 2026. Activity: Comparative Analysis of Statistical and Machine Learning Models for Predictive Analytics. Page 1 requires dataset and SDG identification, student names, USNs, signatures and faculty valuation fields. Page 2 defines the following phases; pages 3 and 4 provide phase sections, and page 5 asks for final results and SDG justification.

| Phase | Required component | NeuroMod implementation |
|---|---|---|
| 1 | Problem identification | Define the effect of modulation on network performance |
| 1 | Dataset selection | Explain benchmark data and self-generated run-level dataset |
| 1 | EDA | Descriptive statistics, plots, correlations |
| 1 | Simple linear regression | Activation gain predicting validation loss |
| 1 | Multiple linear regression | Gain, attention suppression, learning multiplier and noise predicting loss |
| 1 | Regression assumption testing | Linearity, residual normality, homoscedasticity, independence, multicollinearity |
| 1 | Estimator validation | Cross-validation and bootstrap coefficient stability |
| 1 | Phase results | Coefficients, uncertainty, predictive performance and interpretation |
| 2 | Feature selection | Mutual information, LASSO and/or permutation importance |
| 2 | Regularization | Ridge and LASSO |
| 2 | ML development | Random Forest; XGBoost as additional model |
| 2 | Model evaluation | MAE, RMSE, R² |
| 2 | Comparative analysis | Classical versus nonlinear regressors |
| 2 | Final model selection | Justify with held-out performance and interpretability |
| 2 | Real-world interpretation | Robustness and experimental configuration screening |
| 2 | Final report and presentation | Report, PPT and supporting code |

Primary SDG: 9, Industry, Innovation and Infrastructure, especially research and technological capability. This is an indirect research contribution, not demonstrated industrial or societal impact. Do not claim energy savings without measuring energy. Student details must remain editable placeholders.

## 4. System architecture and the two-model distinction

```mermaid
flowchart TD
    A[Controlled benchmark data] --> B[Baseline or modulated classifier: Model A]
    C[Experiment configuration and random seed] --> B
    B --> D[Measured run metrics and learning curves]
    D --> E[Run-level experimental dataset]
    E --> F[Phase 1: statistical regression and diagnostics]
    E --> G[Phase 2: regularized and ML regressors: Model B]
    F --> H[Comparative evaluation]
    G --> H
    H --> I[Report and Streamlit research dashboard]
```

Model A is the research subject: a small PyTorch classifier that learns a benchmark task. Model B is a family of regression models that predict Model A's measured final validation loss from experimental conditions. The benchmark dataset trains Model A; the experimental dataset trains Model B. Never confuse their splits, labels, metrics or purposes. The AAT is a regression project even though Model A performs classification.

## 5. Research questions and hypotheses

- H1: Activation gain influences final validation loss; test the gain coefficient and investigate nonlinear effects.
- H2: Suppressing known irrelevant features may improve robustness when those features contain noise.
- H3: Modulation may have nonmonotonic effects; intermediate values may outperform extremes.
- H4: Attention suppression and noise may interact; test an explicit interaction term.
- H5: Nonlinear regressors may predict run performance more accurately than linear regressors on unseen configurations.
- H6 (optional): Weight preservation may reduce forgetting during sequential learning.

For coefficient tests, null hypotheses are zero effects conditional on the model specification. Use two-sided tests unless a directional test was specified before observing results. Report effect sizes, confidence intervals and p-values, not only significance. Treat exploratory comparisons as exploratory; consider Holm correction for multiple planned tests. Negative results are valid. A model predicting performance well does not prove a biological mechanism or a causal effect outside the controlled experiment.

## 6. Model A: precise mathematical specification

### 6.1 Baseline

A conventional neuron computes `z = W x + b`, followed by an activation. Use a small MLP with input dimension 20, hidden widths 64 and 32, tanh activations and two output logits. Use cross-entropy loss directly on logits (no softmax before loss). Use plain SGD without momentum for the core experiment, base learning rate 0.05, batch size 64, 30 epochs. These are pilot defaults; freeze them before the full experiment. No dropout or batch normalization in the core architecture because they introduce additional interactions. Initialize both baseline and modulated networks identically for matched seeds. Baseline configuration is gain=1, attention suppression=0, learning multiplier=1 at each noise level.

### 6.2 Attention modulation

For each input feature, `x'_i = a_i x_i`. In the controlled benchmark, the first 5 features are informative and the remaining 15 are known distractors. Set `a_i = 1` for informative features and `a_i = 1 - attention_suppression` for distractors. Suppression lies in [0,1]. This is an oracle feature mask supplied by the experiment designer, not learned attention. The experiment measures the benefit of gating known distractors; it must not claim that the network discovered relevance. Compare with an optional random mask of equal size and a feature-removal baseline. Do not apply this oracle mask to MNIST without a defensible definition of relevant pixels.

### 6.3 Activation gain

For each hidden layer use `h = tanh(g * (W h_prev + b))`, with positive gain g. Gain=1 recovers the baseline. Apply gain to hidden layers only, not logits. For a sigmoid illustration, `sigmoid(g*z)` changes response steepness; actual training uses tanh. Large gains can saturate activations and alter gradient flow. Fixed gain can also be absorbed into weights in some architectures, so do not claim increased representational capacity. The study concerns training dynamics under fixed initialization and optimization conditions.

### 6.4 Learning modulation

Use `w_next = w - eta * m * grad(loss)`. Implement as SGD learning rate `eta*m`. A constant multiplier is exactly a learning-rate change in this setup, not a new reward-learning mechanism. Do not multiply gradients AND learning rate. The dynamic feedback-dependent version is deferred. Record effective learning rate as metadata, not as an additional regression predictor alongside m when eta is fixed.

### 6.5 Optional memory preservation

For sequential tasks A and B, snapshot parameters after A and train B with `L_total = L_B + lambda * sum((w - w_old)^2)`. Evaluate A before and after B and B after training. Compare lambda=0 against positive values; report forgetting `accuracy_A_before - accuracy_A_after` and B performance. This is simple weight anchoring, not full Elastic Weight Consolidation (EWC). Keep this separate from the core experiment and its regression dataset.

## 7. Benchmark dataset and noise protocol

Core task: reproducible synthetic binary classification with known informative and irrelevant features. Generate 6,000 examples with 20 independent standard normal features using a dedicated fixed data seed (e.g. 2026). Define score from clean informative features as `1.2*x0 - 0.9*x1 + 0.8*x2*x3 + 0.5*sin(x4) + epsilon`, where epsilon is independent Gaussian label noise with standard deviation 0.2. Label is 1 if score > 0, else 0. The remaining features never enter the label rule. This synthetic benchmark is intentionally controlled and does not establish real-world generalization.

Create stratified train/validation/test splits of 60/20/20 once and save indices. Fit any scaler only on clean training data and reuse it. Default: use standardized generated inputs directly without additional scaling. For each noise level, add independent Gaussian perturbations of standard deviation `noise_std` to distractor features only, after labels are generated. Use deterministic split-specific noise seeds; reuse the same underlying noise draws across matched configurations and scale them by noise_std. Train and validate at the specified noise level. Also optionally evaluate on clean inputs and a separately defined unseen noise level to distinguish matched-condition performance from distribution-shift robustness. Because distractors are already irrelevant, increased distractor noise may or may not hurt; do not force a trend. Optional follow-up: informative-feature corruption as a separate protocol, not mixed into the primary dataset.

MNIST is an optional external benchmark for gain and learning-rate experiments. Download via torchvision only when requested; do not make internet access a prerequisite for the core project. Document its separate preprocessing and splits. Do not pool incompatible tasks into one regression dataset without explicit task features and a justified evaluation design.

## 8. Experimental design and execution

Full factorial design:

| Factor | Values |
|---|---|
| gain | 0.5, 1.0, 1.5, 2.0 |
| attention_suppression | 0.0, 0.3, 0.6, 0.9 |
| learning_multiplier | 0.5, 1.0, 1.5 |
| noise_std | 0.0, 0.1, 0.2, 0.3 |
| training seeds | 11, 22, 33, 44, 55 |

192 unique configurations × 5 seeds = 960 runs. Baseline rows are included in this grid, not duplicated. Randomize execution order reproducibly. Use matched seeds for initialization, data order and noise to enable paired comparisons. Record separate RNG streams. Set Python, NumPy and PyTorch seeds; use deterministic algorithms where supported and log limitations. Use CPU by default for reproducibility and small workloads, CUDA optional. Never require a GPU. Keep train/validation splits, architecture, epochs, optimizer and batch size fixed. No early stopping in the primary experiment; final validation loss is at the fixed final epoch. Save learning curves each epoch. Measure wall time with a monotonic clock and synchronize CUDA if applicable; do not interpret timing as energy.

Profiles: smoke = 2 gains × 2 suppression levels × 1 multiplier × 2 noise levels × 2 seeds, 2 epochs, 600 examples; pilot = reduced grid with 3 seeds and full benchmark, 10–30 epochs; full = grid above. Smoke outputs must not be mixed with full outputs. Use pilot to assess runtime and numerical stability, then freeze settings and document changes. Provide progress logging, resume by deterministic run ID, atomic writes, and failure status. Failed runs must not be silently discarded or converted to arbitrary losses. Report failure rates by condition; exclude nonfinite targets from regression with explicit accounting.

## 9. Experimental dataset schema

One row per completed or attempted training run. CSV is mandatory; Parquet optional. Use a stable hash of canonical config + seed + experiment version as run_id. config_id excludes seed. Include manifest with config hash, code version, environment, data seed and split hash.

| Column | Type | Meaning |
|---|---|---|
| run_id | string | unique run identifier |
| config_id | string | unique factor combination |
| seed | int | training replicate identifier |
| gain | float | activation gain |
| attention_suppression | float | distractor attenuation |
| learning_multiplier | float | learning-rate factor |
| noise_std | float | input perturbation SD |
| effective_lr | float | base_lr times multiplier |
| epochs | int | fixed training budget |
| final_train_loss | float | mean training cross entropy |
| final_val_loss | float | primary regression target |
| final_val_accuracy | float | secondary outcome in [0,1] |
| clean_val_accuracy | float/null | optional clean evaluation |
| convergence_epoch | int/null | first epoch reaching predeclared validation loss threshold, e.g. 0.4; null if not reached |
| duration_seconds | float | elapsed training time |
| status | string | success/failed |
| error | string/null | failure reason |
| profile | string | smoke/pilot/full |
| device | string | cpu/cuda |

Learning curve file: run_id, epoch, train_loss, val_loss, train_accuracy, val_accuracy. Store test metrics separately; do not use them for model selection. Save representative checkpoints optionally, not all 960 by default. Illustrative row only: gain=1.5, suppression=0.6, multiplier=1.0, noise=0.2, final_val_loss=0.154. Never insert illustrative rows into actual datasets.

## 10. Statistical analysis: Phase 1

### 10.1 Split and leakage policy

Model B predictors are only the four experimental factors. Never use final accuracy, train loss, convergence epoch, run ID, effective_lr or duration as predictors of final validation loss. Split by config_id so all seeds for one configuration stay together. Hold out approximately 20% of configurations using GroupShuffleSplit with fixed seed; save split assignments. On remaining configurations use GroupKFold (5 folds, or fewer for small profiles). Tune all preprocessing and feature selection inside folds. Holdout is opened only after model selection. Optional secondary analysis holds out entire training seeds to examine seed generalization; do not conflate it with unseen-configuration prediction. Smoke data may be too small for valid diagnostics; skip with a clear message.

### 10.2 EDA

Report shape, types, missingness, duplicate IDs, unique configurations, replicate counts, failed runs and factor balance. Generate descriptive statistics (mean, median, SD, quartiles, min/max), target histogram, boxplots by factor, scatterplots, Pearson and Spearman correlation matrices, learning curves, baseline versus modulation plots at each noise level, and interaction plots of attention × noise with uncertainty across seeds. Label all axes and units. Do not use holdout outcomes to select features or models. Save figures as PNG and optionally SVG.

### 10.3 Simple and multiple linear regression

Fit OLS with intercept using statsmodels on training rows. Simple: `L = beta0 + beta1*gain + error`. Multiple: `L = beta0 + beta1*gain + beta2*attention + beta3*learning_multiplier + beta4*noise + error`. Report coefficients, standard errors, confidence intervals, p-values, R², adjusted R², F statistic and sample size. Explain coefficient units and conditional interpretation. Include a predeclared extended model with centered gain squared and attention×noise interaction; optionally add other interactions only as exploratory. Use hierarchical terms (include main effects with interactions). Compare predictive performance on identical splits. Do not interpret marginal linear slopes as proof of monotonicity.

### 10.4 Regression assumptions

- Linearity: residual-versus-fitted and component/residual plots; inspect curvature, optionally RESET test.
- Residual normality: Q-Q plot and Shapiro-Wilk; interpret p-values with sample size and dependence in mind. Normality concerns residuals, not predictor distributions.
- Homoscedasticity: residual spread plots and Breusch-Pagan test; consider HC3 robust standard errors for heteroscedasticity, noting that HC3 alone does not handle dependence.
- Independence: examine design, shared seeds and repeated configurations. Do not treat arbitrary CSV row order as time series. Matched runs share random sources; ordinary IID standard errors may be optimistic. Report conventional OLS as descriptive and use paired seed-level contrasts or a seed-block bootstrap for uncertainty; with only five seeds, explicitly acknowledge limited inferential precision. Optional mixed-effects model with seed random intercept as sensitivity analysis; avoid overconfident asymptotic claims with few clusters.
- Multicollinearity: VIF for predictors (exclude intercept from interpretation), correlation matrix and condition number. Avoid redundant effective_lr. Center terms for polynomial/interaction model.

Report diagnostic results even if assumptions fail. Do not manipulate data to pass tests. If loss distribution is skewed, consider log-loss-target transformation as a documented sensitivity analysis; evaluate predictions on original scale and account for retransformation bias.

### 10.5 Estimator validation

Use grouped cross-validation for predictive stability. For coefficient stability, resample seed blocks with replacement, preserving all configurations in each sampled block, fit OLS, and store coefficient distributions for 1,000 replicates (configurable). Report percentile intervals and failure counts; five blocks provide weak uncertainty estimates, so label intervals exploratory. For stronger inference increase independent seeds if feasible. Optionally resample configurations for a distinct generalization estimand; explain the difference. Save bootstrap histograms and summary tables. Do not bootstrap individual correlated rows as if independent.

## 11. Advanced modelling: Phase 2

Required models: simple linear, multiple linear, Ridge, LASSO, Random Forest. Add polynomial regression (degree 2) and XGBoost if available. Use sklearn pipelines, StandardScaler for linear regularized models, and PolynomialFeatures(include_bias=False) where applicable. Random Forest and XGBoost do not require scaling. Use identical grouped folds for fair comparison. Suggested tuning grids: Ridge alpha [0.01,0.1,1,10,100]; LASSO alpha [0.0001,0.001,0.01,0.1], max_iter=20000; Random Forest n_estimators [100,300], max_depth [3,6,None], min_samples_leaf [2,5]; XGBoost n_estimators [100,300], max_depth [2,4], learning_rate [0.03,0.1], subsample=0.8, colsample_bytree=1. Limit parallelism to avoid resource exhaustion. Include DummyRegressor(mean) as sanity baseline. XGBoost optional dependency must fail gracefully.

Feature selection: compute mutual information on training data, LASSO nonzero coefficients after scaling, and permutation importance on held-out validation folds. With four factors, compare all-feature and selected-feature models rather than assuming selection helps. If selecting k features, tune k within grouped CV. Correlated features can distort importance; do not call importance causal evidence.

Metrics: MAE = mean absolute error; RMSE = square root of mean squared error; R² = 1 - SSE/SST (can be negative). Report fold mean and SD, holdout metrics, predicted-versus-observed scatter, residual distribution and errors by noise level. Choose final model using lowest mean CV RMSE, with interpretability as tie-breaker when scores are practically similar (predeclare e.g. within 1%). Evaluate the chosen model on held-out configurations. For comparative reporting, evaluate other frozen models on the same holdout without retuning. Save fitted pipeline and metadata using joblib; load only locally generated trusted artifacts. Include prediction uncertainty only if a validated method is implemented; otherwise report CV error as aggregate context, not a per-prediction confidence interval.

## 12. Streamlit dashboard

Build an optional but recommended local application with pages: Overview (research motivation, architecture, limitations); Experiments (filter measured runs, baseline comparisons, learning curves); Phase 1 (EDA, coefficients, diagnostics, bootstrap); Phase 2 (CV and holdout metrics, feature importance, model comparison); Predictor (four sliders, predicted final validation loss, baseline at same noise); SDG and conclusions. Slider ranges must match training ranges. Flag combinations outside the observed grid as interpolation and prohibit extrapolation by default. Display model name, dataset profile, run count and validation error. If artifacts are missing, show instructions to generate them, not invented charts. Clearly distinguish measured results from surrogate predictions. A mathematical neuron demo may show sigmoid/tanh response and learning multiplier with explicit illustrative labels. Do not present synthetic demo curves as actual training. No external API or account required.

## 13. Repository layout

```text
neuromod/
  README.md
  pyproject.toml
  requirements.txt
  .gitignore
  configs/{smoke,pilot,full}.yaml
  src/neuromod/
    __init__.py
    config.py
    data.py
    models.py
    train.py
    experiment.py
    schema.py
    eda.py
    statistics.py
    regression.py
    reporting.py
    cli.py
  app.py
  tests/
    test_data.py
    test_models.py
    test_experiment.py
    test_splits.py
    test_regression.py
  notebooks/analysis.ipynb
  artifacts/<profile>/
    manifest.json
    runs.csv
    curves.csv
    splits.csv
    figures/
    tables/
    models/
    report.md
  docs/
    research_background.md
    aat_report.md
    presentation_outline.md
```

Use Python 3.11+, PyTorch, NumPy, pandas, SciPy, statsmodels, scikit-learn, matplotlib, seaborn, PyYAML, joblib, Streamlit, pytest; XGBoost optional. Pin tested dependency versions in a lock or requirements file after testing. Use pathlib, type hints, docstrings, logging and config validation. Avoid hardcoded absolute paths. Exclude generated checkpoints and large artifacts from Git by default. Include sample config files and license information for any external dataset. Notebooks should call shared modules rather than duplicate implementation.

## 14. Required CLI and workflow

Provide these commands (or equivalent documented commands with consistent names):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e '.[dev]'
pytest -q
python -m neuromod.cli experiment --config configs/smoke.yaml
python -m neuromod.cli experiment --config configs/pilot.yaml
python -m neuromod.cli experiment --config configs/full.yaml --resume
python -m neuromod.cli analyze --profile full
python -m neuromod.cli report --profile full
streamlit run app.py
```

The CLI must return meaningful errors, support output directory overrides, validate factor ranges, and refuse mixing incompatible manifests. Analysis command performs EDA, statistics, feature selection and model evaluation. Report command consumes saved metrics, not hand-entered values. Provide a quickstart that can run on CPU without network after dependencies are installed. Full runs may take substantial time; do not promise a runtime before pilot measurement.

## 15. Testing and acceptance criteria

- Data: deterministic generation, no split overlap, correct shape, finite values, binary labels, irrelevant features absent from label rule, noise reproducibility.
- Model: output shape, finite gradients, baseline equivalence at neutral settings with identical weights, suppression affects only designated features, gain changes activation for nonzero input, SGD multiplier matches expected update.
- Experiment: correct grid count (192 configs, 960 runs), unique IDs, deterministic config serialization, resume skips completed compatible runs, failed runs logged, curves contain expected epochs, primary target computed from validation not training.
- Analysis: no config overlap across train/holdout or grouped folds, predictors restricted to four factors, preprocessing fitted within folds, metric calculations checked against known arrays, model serialization round-trip, small-data handling.
- Integration: run smoke profile end to end, produce real CSVs and figures, load dashboard without full artifacts, run pilot if resources permit. Record actual test output and commands in README or execution log. Full scientific conclusions require full or explicitly justified reduced experiment, not smoke results.
- Completion: all mandatory AAT components implemented; report and presentation outline generated; no fabricated data; limitations documented; user can reproduce workflow from a clean checkout.

## 16. Report and presentation requirements

Report follows the PDF: cover page with activity name, dataset, SDG, semester/section, four student detail placeholders and faculty fields; index with page numbers when exported; Phase 1 sections in the order listed in Section 3; Phase 2 sections in the same order; final results and SDG justification. Include problem statement, objectives, architecture, mathematical definitions, dataset provenance, experimental controls, diagnostics, coefficients, model comparison, limitations, reproducibility and references. Use actual generated plots and tables. If no full run exists, mark results pending. Provide Markdown report and slide outline; optionally generate DOCX/PDF/PPTX when explicitly requested or supported by installed tooling. Suggested slides: title, motivation, biological inspiration, research questions, architecture, benchmark, factorial design, EDA, regression, diagnostics, regularization, ML comparison, final findings, SDG, limitations and future work. Do not invent student details or faculty approval.

## 17. Implementation milestones

1. Scaffold repository and config validation; implement deterministic benchmark and baseline MLP.
2. Add gain and attention gates, learning multiplier, unit tests and baseline equivalence.
3. Implement experiment runner, logging, manifests, CSV schemas, resume and smoke run.
4. Run pilot, inspect failures and runtime, freeze design; obtain faculty approval for dataset approach.
5. Run full factorial experiment or documented reduced design; preserve raw artifacts.
6. Implement grouped splits, EDA, OLS, assumption tests and bootstrap.
7. Implement regularized and nonlinear regressors, feature selection, grouped tuning and final evaluation.
8. Build dashboard, report generator and presentation outline; run integration tests and document reproducibility.
9. Only after core completion, consider dynamic modulation or memory experiments.

## 18. Long-term research extensions (not core requirements)

Stage 2: dynamic state controller. Define state vector s_t and update `s_(t+1) = clip(rho*s_t + (1-rho)*f(context_t, feedback_t), bounds)`. Controller may use training loss, uncertainty or input statistics available at the time; never use future labels or validation/test labels during inference. Compare fixed modulation, ordinary learning-rate schedules and dynamic controller under equal compute. Study ablations and stability. This is a proposed starting equation, not a validated design.

Stage 3: persistent state across sequences; evaluate history dependence, reset conditions, drift and reproducibility. Stage 4: interacting memory, attention, reasoning and learning modules with explicit interfaces. Stage 5: investigate integrated brain-inspired adaptive architecture, potentially on language tasks. No claim of consciousness or human-equivalent emotion. Memory preservation experiment described in Section 6.5 can bridge stages. More ambitious extensions require separate literature review and evaluation protocols.

## 19. Learning roadmap and literature starting points

Learn biological neurons, action potentials, synapses, neurotransmitters and neuromodulators, synaptic plasticity; then artificial neurons, activation functions, forward propagation, backpropagation, SGD, PyTorch custom modules, gating, experimental design, regression diagnostics, continual learning and dynamic controllers.

Suggested literature (bibliographic starting points from general knowledge; verify exact publication metadata and obtain legitimate copies before citing in academic submission):

- Marder (2012), *Neuromodulation of Neuronal Circuits: Back to the Future*, Neuron — biological context and circuit modulation.
- Schultz, Dayan and Montague (1997), *A Neural Substrate of Prediction and Reward*, Science — reward prediction signals, not a justification for equating SGD with dopamine.
- Doya (2002), *Metalearning and Neuromodulation*, Neural Networks — computational links between modulation and learning parameters.
- Perez et al. (2018), *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI — feature-wise modulation in artificial networks.
- Kirkpatrick et al. (2017), *Overcoming Catastrophic Forgetting in Neural Networks*, PNAS — continual learning and EWC, distinct from our simple anchoring penalty.
- James et al., *An Introduction to Statistical Learning* — regression, regularization, resampling and tree models; https://www.statlearning.com/.
- PyTorch documentation: https://pytorch.org/docs/stable/ ; scikit-learn: https://scikit-learn.org/stable/ ; statsmodels: https://www.statsmodels.org/ ; Streamlit: https://docs.streamlit.io/.

## 20. Limitations and final definition

The core experiment uses a synthetic task, oracle distractor information, static modulation, fixed training budget and limited seed replication. Constant learning modulation is ordinary learning-rate scaling. Gain can be a reparameterization. Results cannot establish biological validity, general superiority, emotion, consciousness or performance on LLMs. SDG relevance is indirect. Faculty acceptance of the self-generated dataset is unresolved. Full experimental results, runtime and winning regression model are unknown until measured. If faculty requires an existing real-world regression dataset, seek approval for a revised design rather than pretending the generated run dataset meets that constraint.

Final objective: build a reproducible experimental neural network laboratory and use statistical and machine learning regression to explain and predict how controlled modulation settings affect learning performance. The deliverables are working code, measured experimental data, statistical diagnostics, comparative regressors, a research dashboard and AAT documentation. The project is successful if it produces reliable evidence, including evidence of no benefit, rather than if a preferred mechanism wins.
