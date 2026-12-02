# Viva questions and answers

1. **What inspired the project?** Biological modulatory systems can change how neurons or circuits respond. We tested a computational analogy using three fixed controls.
2. **Is this dopamine or a brain simulation?** The implementation is a standard artificial classifier with scaled hidden activations, oracle input gating and learning-rate scaling. It represents no molecules or subjective states.
3. **What does gain do?** It scales the preactivation before tanh. A larger value steepens the response near zero and may saturate large input magnitudes.
4. **Why call the gate an oracle?** The experimenter knows which features were excluded from the label rule. The classifier receives that information through a fixed mask.
5. **How are labels generated?** A thresholded score combines two linear effects, a product and a sine term, with independent label noise.
6. **Where is experimental noise added?** Only to the 15 distractors after labels exist. This protocol changes the noise level consistently for training and matched validation. It does not test transfer to unexpected test-time corruption.
7. **Why use synthetic data?** Relevance and corruption can be controlled. This limits external validity and requires faculty acceptance for the AAT.
8. **What is a matched baseline?** The same noise level and training seed with neutral gain, no suppression and multiplier one.
9. **What does crossing the convergence threshold mean?** Validation loss first reaches at most 0.4 within the training budget. A run without crossing has no observed convergence epoch.
10. **How do Model A and Model B differ?** Model A classifies individual examples. Model B regresses Model A's measured final loss against run settings.
11. **Why group by configuration?** Different seeds of an otherwise identical setting should stay together. Random row splitting would leak identical predictors across development and holdout.
12. **What is the difference between classifier test data and surrogate holdout?** The classifier test partition holds out synthetic examples. Surrogate holdout holds out entire settings.
13. **How is nonlinearity checked?** Compare observed interior gain levels to an endpoint line under matching, inspect residual plots, and estimate a gain-squared term.
14. **What is an interaction?** The effect of changing one factor depends on a second. The noise interaction is the difference between matched suppression effects at two noise levels.
15. **Why bootstrap by seed?** Rows sharing one seed are matched across settings. Resampling whole seed blocks preserves this structure. Five blocks support limited inference.
16. **What does high VIF mean?** A regressor has high linear dependence with other predictors, which inflates the conventional coefficient variance.
17. **What does a Breusch–Pagan result indicate?** It screens for nonconstant residual variance under its test assumptions. HC3 adjusts the standard errors for heteroscedasticity but does not solve seed dependence.
18. **Why compare Ridge, LASSO and forests?** Ridge shrinks coefficients, LASSO can zero some coefficients, and a forest can learn nonlinear threshold relationships.
19. **How do you choose a model?** Use the development CV RMSE and predeclared simplicity tie-break. Holdout metrics characterize the frozen decision.
20. **Is R² the classifier accuracy?** R² measures performance of the run-level surrogate against loss targets. Classifier accuracy is the fraction of correct class predictions.
21. **Is feature importance causal?** A shuffled-feature score measures model reliance under a perturbation. The factorial matched contrasts answer different questions about observed settings.
22. **Can the best tested setting be called globally optimal?** It ranks first within the tested grid and seeds. A new study would be needed to assess nearby points or other tasks.
23. **What is the SDG 9 connection?** The project supports reproducible study of adaptive computing through tested code and datasets. It does not measure industrial impact or energy savings.
