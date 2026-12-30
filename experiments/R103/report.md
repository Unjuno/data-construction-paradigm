## R103 reversal under weak linkage failure
FAIL. Frozen zero minus selected gap at .10 was −12.7571e−9, and even with retuned decoding −5.3588e−9. Matched gain +4.4197e−9 crosses zero at mismatch .02573046. Selected frozen becomes worse than no bit at .109484 versus .245716 for zero. Thus the R102 result is fragile under this shift.

Self-audit. One Bernoulli event swaps auxiliary family for the whole collection while preserving its marginal frequencies. Conditional downstream losses are fixed, so frozen risk is affine in mismatch. The diagnostics use no true deployment labels. The retuned comparator knows mismatch probability only. R101 replay, affine residuals and no-information check at .5 passed. This tests a specified shift and does not estimate its prevalence. Next choose a robust threshold using a bounded shift model.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. linkage.csv cumulative 1.781 s. Identical deployment costs to R101. At .10 both frozen methods still improve over no bit but at substantial additional cost.
