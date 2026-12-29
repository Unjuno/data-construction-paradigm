## R129 reversal between endpoint laws
FAIL. Frozen minus affine MSE at .3 was −.007090 [−.007274,−.006906]. The same contrast was positive at 0 and .6 (+.001869, +.007077) but negative at .15 and .45 (−.003072, −.001801). At .3 affine total .033805 and supplied-persistence risk .023449 for its action. Frozen .026715 and .023287 respectively. Most of the discrepancy is readout excess, not the acquisition difference.

Self-audit. Original choices and endpoint-averaged total errors replayed R128. Intermediate likelihoods and values used only for evaluation. Forward and backward recurrences matched at .3. The different strength is unseen by the fitted readouts, but the persistence family is unchanged. Historical training draws, no population sampling of new laws. Next freeze actions and expand the posterior support by interpolation.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. missing.csv training replay 7.288 s, cached evaluation 14.967 s. The ideal comparator knows persistence, still infers drift. No new calibration observations.
