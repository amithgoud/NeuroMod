# Data dictionary

The benchmark has one row per synthetic example. It is regenerated from the manifest data seed; the repository saves example indices and split membership in `benchmark_splits.csv`.

| Benchmark field | Meaning |
|---|---|
| example_index | Zero-based generated observation ID |
| x0–x4 | Standard-normal features that contribute to the label rule |
| x5–x19 | Standard-normal distractors; additional normal noise with configured SD is applied here |
| epsilon | Independent label-score noise, SD 0.2 |
| y | Binary label from the sign of the pre-corruption score |
| split | Stratified train, validation or classifier test partition |

The experiment CSV has one row per attempted classifier training run.

| Run field | Meaning |
|---|---|
| run_id | Deterministic hex ID for settings, seed, version and design |
| config_id | ID for four settings, shared by seed replicates |
| seed | Training seed; controls initialization and batch order |
| gain | Positive multiplier on each hidden preactivation |
| attention_suppression | Fraction of known distractor input removed |
| learning_multiplier | Scales the base SGD learning rate |
| noise_std | SD of extra Gaussian noise on distractors |
| effective_lr | Base learning rate × multiplier |
| epochs | Fixed training budget |
| final_train_loss | Mean training cross entropy at the final epoch |
| final_val_loss | Mean matched-noise validation cross entropy at the final epoch; Model B target |
| final_val_accuracy | Fraction of correct validation labels |
| clean_val_accuracy | Validation accuracy with additional distractor noise removed |
| convergence_epoch | First epoch at or below validation loss threshold; blank if unreached |
| duration_seconds | Measured run duration |
| status, error | Success or failure, and reason where applicable |
| profile, device | Training protocol name and CPU/CUDA device |

`curves.csv` contains run ID, epoch, train/validation loss and train/validation accuracy. `test_metrics.csv` contains run ID, test loss and test accuracy evaluated on independent benchmark examples after training. `splits.csv` contains run and configuration IDs, Model B development/holdout/excluded assignment and the development validation fold. `holdout_predictions.csv` provides run/configuration identity, noise SD, measured loss, surrogate name and predicted loss. Only the four experimental factors are Model B inputs.
