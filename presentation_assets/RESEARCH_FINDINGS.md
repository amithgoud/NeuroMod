# Research findings

The **full** design measured 960 successful runs out of 960 across 192 configurations, with 0 failures. It generated 28,800 learning-curve rows and 960 classifier test rows.

## Gain and nonlinearity

The matched mean changes in cross entropy were 0.5→1 (-0.12569), 1→1.5 (-0.03778), 1.5→2 (+0.00917). Negative changes favor the higher setting. Holding noise, gate, learning multiplier and seed fixed, each interior gain lies below the line joining endpoint losses on average. This comparison describes curvature across the studied levels. The OLS curvature coefficient below uses a separate estimand.

| low | high | mean | seed_sd | seeds | negative_seeds | matched_rows |
|---|---|---|---|---|---|---|
| 0.5 | 1 | -0.125686 | 0.00619117 | 5 | 5 | 240 |
| 1 | 1.5 | -0.0377832 | 0.0108518 | 5 | 5 | 240 |
| 1.5 | 2 | 0.00916682 | 0.00540164 | 5 | 0 | 240 |

| gain | lower_gain | upper_gain | mean | seed_sd | seeds | negative_seeds | matched_rows |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 2 | -0.074252 | 0.00833795 | 5 | 5 | 240 |
| 1.5 | 0.5 | 2 | -0.060601 | 0.00229761 | 5 | 5 | 240 |

![Factor response by distractor noise](figures/factor_response.png)

## Attention and robustness

Positive suppression is compared with zero at the same seed, gain, learning multiplier and noise. The difference-in-differences subtracts the suppression effect at the lowest noise from the effect at the highest noise. Negative values mean a larger measured suppression benefit at the higher noise. This is robustness under matched train and validation noise on known distractors. Generalization to unexpected test-time corruption remains untested.

At suppression 0.9, the mean suppression benefit grew from noise SD 0 to 0.3. The paired difference was -0.005477 (seed SD 0.005085). Judge its size against the separate suppression effects and five-seed variability.

| noise_std | attention_suppression | mean_loss_change | seed_sd | seed_count | matched_pairs |
|---|---|---|---|---|---|
| 0 | 0.3 | -0.019383 | 0.00450215 | 5 | 60 |
| 0 | 0.6 | -0.0335534 | 0.00701542 | 5 | 60 |
| 0 | 0.9 | -0.046257 | 0.00742741 | 5 | 60 |
| 0.1 | 0.3 | -0.0205228 | 0.00487228 | 5 | 60 |
| 0.1 | 0.6 | -0.0349782 | 0.00807039 | 5 | 60 |
| 0.1 | 0.9 | -0.0485581 | 0.00922152 | 5 | 60 |
| 0.2 | 0.3 | -0.0210842 | 0.00468399 | 5 | 60 |
| 0.2 | 0.6 | -0.035908 | 0.00846342 | 5 | 60 |
| 0.2 | 0.9 | -0.0503198 | 0.0103511 | 5 | 60 |
| 0.3 | 0.3 | -0.0214167 | 0.00439727 | 5 | 60 |
| 0.3 | 0.6 | -0.0366999 | 0.00844278 | 5 | 60 |
| 0.3 | 0.9 | -0.0517335 | 0.0110588 | 5 | 60 |

| suppression | low_noise | high_noise | mean | seed_sd | seeds | negative_seeds | matched_rows |
|---|---|---|---|---|---|---|---|
| 0.3 | 0 | 0.3 | -0.0020337 | 0.00203584 | 5 | 4 | 60 |
| 0.6 | 0 | 0.3 | -0.00314651 | 0.0044067 | 5 | 3 | 60 |
| 0.9 | 0 | 0.3 | -0.00547654 | 0.00508494 | 5 | 5 | 60 |

## Interactions among modulation controls

These exploratory contrasts compare the change from the lowest to the highest level of the first control at the two endpoint settings of the second control. A nonzero mean describes interaction at those settings. Averaging across remaining factors can hide differences within the grid.

| changed_factor | low | high | conditioning_factor | conditioning_low | conditioning_high | mean | seed_sd | seeds | negative_seeds | matched_rows |
|---|---|---|---|---|---|---|---|---|---|---|
| gain | 0.5 | 2 | attention_suppression | 0 | 0.9 | -0.0819906 | 0.0175874 | 5 | 5 | 60 |
| gain | 0.5 | 2 | learning_multiplier | 0.5 | 1.5 | 0.0424015 | 0.0227519 | 5 | 0 | 80 |
| attention_suppression | 0 | 0.9 | learning_multiplier | 0.5 | 1.5 | -0.0148611 | 0.0105231 | 5 | 5 | 80 |

## Learning rate and convergence

The target threshold was validation cross entropy ≤ 0.4. The reach rate uses all successful runs. Restricted waiting time uses the observed first crossing and charges 31 epochs to runs that did not cross in 30 observed epochs. The reported mean is an operational summary within this budget.

Mean restricted crossing time by multiplier was 0.5 (3.98 epochs), 1 (2.27 epochs), 1.5 (1.71 epochs).

| learning_multiplier | runs | reached | reach_fraction | mean_restricted_epochs | seed_sd_epochs |
|---|---|---|---|---|---|
| 0.5 | 320 | 320 | 1 | 3.98438 | 0.284272 |
| 1 | 320 | 320 | 1 | 2.26875 | 0.0927025 |
| 1.5 | 320 | 320 | 1 | 1.70938 | 0.133317 |

![Threshold crossing](figures/convergence.png)

## Best tested setting and matched neutral

The lowest mean-loss setting within the tested grid was **gain=2, attention_suppression=0.9, learning_multiplier=0.5, noise_std=0**. Its mean validation cross entropy was **0.130660** (seed SD 0.003398), with mean validation accuracy **94.73%**. On separate classifier test examples, this setting's mean accuracy was 94.75% and mean test cross entropy was 0.119367. The setting was ranked by validation loss.

The best setting beat its same-seed, same-noise neutral baseline in **5/5** pairs. The mean paired change was **-0.064754**. Across all eligible nonneutral settings, **513/940** comparisons favored modulation. Selection of the best setting from this grid introduces selection optimism.

The average change across seed-level means was +0.020706. Across the tested grid, 1/5 seeds showed a lower average loss with modulation. The count of improvements and average loss change answer different questions, since improvements and deteriorations can have different sizes.

| seed | mean_delta | favorable_pairs | pairs |
|---|---|---|---|
| 11 | 0.0150061 | 104 | 188 |
| 22 | 0.0295444 | 109 | 188 |
| 33 | 0.0317829 | 88 | 188 |
| 44 | -0.012397 | 124 | 188 |
| 55 | 0.0395945 | 88 | 188 |

![Matched learning curves](figures/matched_learning_curves.png)

## Phase 1 inference

OLS is fit on development settings. Conventional p-values and Holm adjustment are descriptive because errors can depend across rows within training seeds. Evaluate signs and intervals jointly with residual diagnostics. HC3 adjustments address variance heterogeneity and leave seed dependence unresolved. Seed-block percentile intervals preserve matched seed rows and are exploratory with only 5 distinct seeds.

| model | term | coefficient | p | holm_p |
|---|---|---|---|---|
| Simple | gain | -0.0960437 | 5.16588e-120 | 1.03318e-119 |
| Extended | gain_squared | 0.142378 | 1.15316e-121 | 3.45948e-121 |
| Extended | attention_noise | -0.0285448 | 0.381563 | 0.381563 |

The matched endpoint contrast and fitted OLS interaction point in the same direction. The two quantities use different data subsets and scales.

| model | term | lower | median | upper |
|---|---|---|---|---|
| Extended | attention_noise | -0.0470167 | -0.0280355 | -0.0119996 |
| Extended | gain_squared | 0.133635 | 0.142378 | 0.149709 |
| Simple | gain | -0.104244 | -0.0960437 | -0.0878494 |

| model | shapiro_p | breusch_pagan_p | reset_p | bootstrap_failures |
|---|---|---|---|---|
| Simple | 3.66361e-15 | 0.338388 | 3.00097e-117 | 0 |
| Multiple | 4.37115e-14 | 2.59401e-27 | 1.00278e-57 | 0 |
| Extended | 2.88464e-14 | 4.99981e-10 | 0.0295976 | 0 |

For extended OLS, Shapiro–Wilk p = 2.885e-14, Breusch–Pagan p = 5e-10,
and RESET p = 0.0296. The largest non-intercept VIF is 1.012. Use the
[residual plots](figures/extended_diagnostics.png) when interpreting these checks. Small diagnostic p-values flag
misfit under conventional assumptions, and dependence limits their calibration here.

## Phase 2 surrogate

Random Forest was selected by grouped development CV (RMSE 0.012752). On 39 held-out configurations it achieved MAE 0.005639, RMSE 0.009623 and R² 0.986213.

| model | mae | rmse | r2 |
|---|---|---|---|
| Dummy | 0.0767016 | 0.0822249 | -0.00653611 |
| Simple | 0.043066 | 0.0509162 | 0.614046 |
| Multiple | 0.033511 | 0.0422864 | 0.73379 |
| Ridge | 0.0335506 | 0.0423046 | 0.733561 |
| LASSO | 0.034494 | 0.0428408 | 0.726764 |
| Selected Ridge | 0.0334372 | 0.042228 | 0.734525 |
| Extended | 0.0265419 | 0.0333038 | 0.834876 |
| Polynomial | 0.0250291 | 0.0301049 | 0.865074 |
| Random Forest | 0.0056386 | 0.00962312 | 0.986213 |

MAE and RMSE use validation cross-entropy units. R² compares surrogate prediction error with variation in measured run-level loss. The grouped holdout represents new configurations of this same benchmark. It shares the benchmark protocol and seed set and gives no direct measure of transfer to other tasks or seeds.

## Limits and conclusions

The factorial results address causal contrasts within a fixed synthetic intervention protocol. They are descriptive summaries over tested settings and seed blocks. Phase 1 model-based inference remains limited by the dependence structure and few seed blocks. Phase 2 supports relative predictive comparison on one frozen configuration holdout. The project uses static equations, a researcher-supplied gate, and a fixed training budget; it models no neurotransmitters, consciousness or emotions.

[Source tables](tables/verification.json) · [Experiment manifest](tables/experiment_manifest.json) · [Academic references](references/REFERENCES.md)
