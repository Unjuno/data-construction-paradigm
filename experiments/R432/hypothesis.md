## Orienting the binary detector
H. Replacing jump-two by jump-one in the 48/16 split improves MAE by >.005 but may still lose to pure change.
T. 8192 independent R431 queries with prefix 432. Same permutation for both orientations, k=4,8,12 change slots per row and pure change. Compare paired MAE and rate-clipping. For each true parameter pair compute central finite differences (1e-5) of endpoint with respect to rate at fixed jump-one or fixed jump-two mass. Record mean absolute rate sensitivity. Check against R419.
D. 95% paired t interval for jump-two minus jump-one at 48/16 above .005 PASS, below FAIL else UNCERTAIN. Pure change and sensitivities descriptive.
C. Sensitivity differs despite symmetric jump priors. Correlated errors, clipping and curvature can defeat local predictions.
U. Fixed stationary family and random observation layout. No optimizer tuned on evaluation.
