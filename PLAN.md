# Implementation plan

The project specification defines the experiment and acceptance criteria. Use one artifact directory per profile.

1. Validate the configuration and implement the seeded benchmark, fixed stratified splits, and baseline MLP.
2. Add static modulation and verify neutral equivalence, oracle gating and the SGD update.
3. Journal attempted runs with reproducible identifiers and manifests. Run the core unit tests and 16-run smoke experiment before any larger training.
4. Run the 108-run, 10-epoch pilot. Review failures and elapsed time. Keep the specified 30-epoch full grid unless pilot observations warrant a documented change. The student confirms faculty acceptance of the generated dataset.
5. Execute and preserve the full factorial design. Size a reduced design only if measured pilot runtime or runtime constraints justify it.
6. Implement grouped splits, training-only EDA, OLS and assumption diagnostics, and seed-block bootstrap.
7. Tune surrogate models on the same grouped folds. Freeze selection before holdout evaluation and save the winning pipeline.
8. Generate the AAT report and presentation outline, verify dashboard states, and record execution commands and observed outcomes.
9. Treat dynamic modulation and memory as future experiments.
