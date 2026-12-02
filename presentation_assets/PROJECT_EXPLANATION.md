# NeuroMod from first principles

## The idea

A classifier can learn differently if the same numerical inputs enter with a different scale or if the weight updates change size. Biological neuromodulation motivates the broad question of how responsiveness and learning can change. NeuroMod isolates three fixed controls in an artificial network. It uses no biochemical simulation, emotions, consciousness or inferred internal states.

## Model A and the benchmark

Draw 6,000 independent 20-dimensional standard-normal vectors for the full protocol. Define a latent score

**score = 1.2x₀ − 0.9x₁ + 0.8x₂x₃ + 0.5 sin(x₄) + ε**, with ε independently drawn from a zero-mean normal distribution with SD 0.2. The label is one for a positive score. The feature generator identifies x₅–x₁₉ as distractors. After labeling, perturb only those features at the chosen noise level. A fixed stratified 60/20/20 split separates classifier training, tuning-free validation and test examples.

The 20→64→32→2 multilayer perceptron computes hidden activations h = tanh(g(Wh+b)). The two output logits go directly to cross entropy. A suppression setting s multiplies the distractor entries by 1−s after noise is added. The gate gets the feature identities from the researcher. Batch SGD applies w ← w − ηm∇L with η = 0.05 and a fixed multiplier m. Training uses batches of 64 for 30 epochs in the full protocol.

A neutral run uses g=1, s=0 and m=1 at the same noise level and seed. All runs use the same benchmark partitions. Within each seed, weight initialization and batch order are matched across settings. Noise streams use the same underlying draws within a split across conditions, scaled by noise SD. Each output row summarizes one attempted training run. The final validation loss is the regression target; classifier test metrics are held separately.

## Model B and the two AAT phases

Phase 1 asks how a linear or explicitly extended model describes loss. It includes development EDA, simple and multiple OLS, a quadratic gain term and attention × noise, conventional intervals, residual checks, VIF, and seed-block bootstrap intervals. A conventional OLS p-value can look overly precise because rows share training seeds and configuration structure. With five distinct seeds, bootstrap resolution remains limited even with 1,000 draws.

Phase 2 evaluates surrogate prediction across unseen configurations of the same benchmark. Whole settings are assigned to a development split or a final holdout. Five group folds within development tune model parameters, preprocessing and feature selection. A candidate within 1% of the lowest CV RMSE can win under the predeclared simplicity order. Freeze candidates before evaluating the holdout. Report MAE, RMSE and R² there. R² is a surrogate loss-prediction metric. Model A accuracy is a separate classification metric.

## How to read the findings

A negative paired loss difference indicates lower validation cross entropy at the new setting. A matched contrast varies one factor and equal-weights seed-level means. The gain curvature contrast compares an interior gain to the straight line between the two endpoints within the same matched blocks. The suppression × noise contrast subtracts the suppression effect at low noise from the suppression effect at high noise. A rank-winning setting is a descriptive winner chosen among the tested grid. Comparing it to its matched neutral is informative, with selection optimism and five-seed limits.

The controlled experiment supports comparisons inside this design. It provides a starting point for dynamic modulation, learned gates and memory experiments. SDG 9 relevance is indirect through reproducible research infrastructure and technological capability.
