## Frozen role ablation — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 26.56 s, audit 7.15 s, reference 2.27 s. Four triple reads and 96 transitions. Outputs are ridge scores (the preregistration called them logits), clipped directly to probabilities.

|Spacing|Original|Swapped|Averaged|Role energy|Cross term|
|---|---|---|---|---|---|
|1|.036230|.032989|.032552|.002058|.001621|
|3|.033134|.033307|.031144|.002077|−.000087|
|5|.032399|.033819|.031010|.002099|−.000710|

Original minus preclip average .002353 [.002055,.002650]. Postclip average identical here. Writing raw score as s+h with symmetric s and antisymmetric h, the excess equals mean h² plus twice mean h(s−y). The second term changes sign. The total penalty stays positive at all three spacings.
Self-audit. Same coefficients and test samples. Direct pooled input reproduced the preclip average in one pass. No test selection. Removing role dependence accounts for an error reduction without changing fits, but role-specific coefficient noise and genuine role interactions are still confounded. Test more training labels.
