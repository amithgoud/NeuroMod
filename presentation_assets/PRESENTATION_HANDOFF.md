# NeuroMod presentation handoff

**Academic project** — Statistical and Machine Learning Analysis of Neuromodulation-Inspired Mechanisms in Artificial Neural Networks. Statistical Modeling (24AM5PCSML), B.M.S. College of Engineering, Department of Machine Learning.

**Headline design** — full. The **full** design measured 960 successful runs out of 960 across 192 configurations, with 0 failures. It generated 28,800 learning-curve rows and 960 classifier test rows. Complete team names, USNs, section, signatures and faculty fields from the course cover sheet. Obtain faculty confirmation that the generated experimental dataset is acceptable.

## Slide sequence and speaker notes

| Slide | Content to put on the slide | Graphic or table | Speaker notes |
|---|---|---|---|
| 1. Title and question | How do fixed modulation controls change classifier loss? | `diagrams/architecture.png` | Introduce Model A as the classifier and Model B as the loss surrogate. |
| 2. Inspiration and scope | Biological changes in responsiveness and learning motivate three artificial controls | `diagrams/mechanisms.png` | The analogy uses static numeric operations. The oracle gate receives feature identities from the design. |
| 3. Benchmark | 20 inputs, five informative, 15 distractors. 3,600 train / 1,200 validation / 1,200 test examples | `diagrams/dataset.png` | Score = 1.2x₀ − 0.9x₁ + 0.8x₂x₃ + 0.5sin(x₄) + ε. Label is 1 when positive. Independent label noise has SD 0.2. Add distractor noise after labeling. |
| 4. Model A | 20→64→32→2 MLP, batch 64, 30 epochs, SGD | `diagrams/mechanisms.png` | Hidden h = tanh(g(Wh+b)); distractors retain 1−s; SGD step is ηm with η=0.05. Cross entropy uses raw logits. |
| 5. Factorial and split design | 192 settings and seeds 11, 22, 33, 44, 55. Whole configurations travel together | `diagrams/workflow.png` | Classifier split separates examples. Surrogate holdout separates settings. The neutral baseline is g=1, s=0, m=1 at matched noise and seed. |
| 6. Phase 1 EDA | Examine loss distribution, Pearson and Spearman correlations | `figures/target.png`, `figures/spearman.png` | EDA for model development uses development settings. Correlation describes association; factorial comparisons identify the controlled setting changes. |
| 7. Phase 1 OLS | Simple gain, four-factor multiple OLS, then squared gain and attention × noise | `tables/coefficients.csv` | Explain coefficient sign in cross-entropy units. Show measured curvature and discuss heteroscedasticity, residual shape and multicollinearity. |
| 8. Diagnostics and bootstrap | Residual, Q–Q and spread plots; seed-block percentile intervals | `figures/extended_diagnostics.png`, `figures/extended_bootstrap.png` | Conventional p-values assume an independent error structure. Five seed blocks constrain uncertainty even with 1,000 draws. |
| 9. Phase 2 methods | Dummy, multiple models, Ridge, LASSO, polynomial and Random Forest; MI and permutation importance | `figures/feature_importance.png` | Fit preprocessing and feature selection inside CV. Optional XGBoost enters the list only when available. |
| 10. Phase 2 results | Random Forest was selected by grouped development CV (RMSE 0.012752). On 39 held-out configurations it achieved MAE 0.005639, RMSE 0.009623 and R² 0.986213. | `figures/model_comparison.png`, `figures/holdout.png` | R² is surrogate agreement with measured run losses. Report classifier accuracy separately. |
| 11. Scientific findings | Lowest tested mean loss 0.130660 at gain=2, attention_suppression=0.9, learning_multiplier=0.5, noise_std=0. Matched change -0.064754 | `figures/factor_response.png`, `figures/matched_learning_curves.png` | Use the findings file for actual gain curvature, attenuation by noise, convergence and seed consistency. The best setting was selected on validation and is confined to the grid. |
| 12. Limitations and SDG 9 | Five training seeds, one synthetic benchmark, oracle gate, fixed controls | `figures/final_paired_baseline.png` | SDG relevance is indirect through reproducible research. Future work tests learned gates, dynamic states and memory in separate protocols. |

## Exact Model B split and results

| split | runs | configurations |
|---|---|---|
| holdout | 195 | 39 |
| train | 765 | 153 |

| model | rmse_mean | rmse_sd | mae | rmse | r2 |
|---|---|---|---|---|---|
| Random Forest | 0.0127515 | 0.00146614 | 0.0056386 | 0.00962312 | 0.986213 |
| Polynomial | 0.0317571 | 0.00140296 | 0.0250291 | 0.0301049 | 0.865074 |
| Extended | 0.0355302 | 0.00312858 | 0.0265419 | 0.0333038 | 0.834876 |
| Selected Ridge | 0.0501163 | 0.00392536 | 0.0334372 | 0.042228 | 0.734525 |
| LASSO | 0.050443 | 0.00369547 | 0.034494 | 0.0428408 | 0.726764 |
| Ridge | 0.0505621 | 0.00369627 | 0.0335506 | 0.0423046 | 0.733561 |
| Multiple | 0.050563 | 0.0037016 | 0.033511 | 0.0422864 | 0.73379 |
| Simple | 0.0532732 | 0.00321769 | 0.043066 | 0.0509162 | 0.614046 |
| Dummy | 0.0757772 | 0.00217461 | 0.0767016 | 0.0822249 | -0.00653611 |

## Settings and numbers for the Phase 1 and findings slides

| Factor | Tested levels |
|---|---|
| gain | 0.5, 1, 1.5, 2 |
| attention_suppression | 0, 0.3, 0.6, 0.9 |
| learning_multiplier | 0.5, 1, 1.5 |
| noise_std | 0, 0.1, 0.2, 0.3 |

The matched mean loss changes by gain were 0.5→1 (-0.12569), 1→1.5 (-0.03778), 1.5→2 (+0.00917). The strongest tested gate's low-to-high
noise interaction contrast was -0.005477 loss units. Mean restricted crossing times were
0.5 (3.98 epochs), 1 (2.27 epochs), 1.5 (1.71 epochs). The best setting outperformed its matched neutral in 5/5
seed pairs. Mean classifier test accuracy for the validation-selected setting was 94.75%.

| model | term | coefficient | p | holm_p |
|---|---|---|---|---|
| Simple | gain | -0.0960437 | 5.16588e-120 | 1.03318e-119 |
| Extended | gain_squared | 0.142378 | 1.15316e-121 | 3.45948e-121 |
| Extended | attention_noise | -0.0285448 | 0.381563 | 0.381563 |

| model | term | lower | median | upper |
|---|---|---|---|---|
| Extended | attention_noise | -0.0470167 | -0.0280355 | -0.0119996 |
| Extended | gain_squared | 0.133635 | 0.142378 | 0.149709 |
| Simple | gain | -0.104244 | -0.0960437 | -0.0878494 |

Use the [diagnostic PNG](figures/extended_diagnostics.png) to accompany the numeric tests. The coefficient
tests are conventional, and the block intervals are exploratory with few seeds.

## Optional demo

Run Streamlit locally. Choose the full design, open Neural Modulation Simulator, select a tested gain, gate, multiplier and noise, then choose a measured training seed. Explain the distinction between the measured loss and the surrogate estimate. In Performance Predictor, a joint-support check blocks extrapolated configurations.

## Source material

[Research findings and precise effects](RESEARCH_FINDINGS.md) · [Project explanation](PROJECT_EXPLANATION.md) · [Data dictionary](DATA_DICTIONARY.md) · [Checklist](AAT_REQUIREMENTS_CHECKLIST.md) · [Viva questions](VIVA_QUESTIONS.md) · [Verified references](references/REFERENCES.md)
