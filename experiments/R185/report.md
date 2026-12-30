## Contrast variance — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Total simulation and audit 1.22 s.

|Reads|Var X|Cov(X,B)|Var(X−B)|Var(X−A)|Accuracy|
|---|---|---|---|---|---|
|3|.131876|.091720|.083397|.083847|.88086|
|4|.073604|.054967|.098632|.101663|.81055|
|6|.073604|.054825|.042079|.042796|.94238|

A,B are spacings 2,4. From three to four marginal reduction .058272 [.057713,.058831], contrast increase .015235 [.014554,.015915], accuracy loss .07031 [.04703,.09359]. Intervals 98.33%. Reference variance unchanged .134962. Twice the covariance loss exceeds the marginal gain, verified by direct identity.
Self-audit. Same latent draws for all arms. Strength used to stratify variance audit only. Both contrasts get noisier but variance alone does not determine ranking error. The extra observation can be ignored, so this refutes improvement under equal averaging only. Test learned weighting without labels.
