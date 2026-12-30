## Raw observation floor — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup .65 s, inference and audit 2.69 s excluding sampling.

|Views|Posterior variance|Realized MSE|Law accuracy|
|---|---|---|---|
|0|.054312|.054268|.500|
|1|.053402|.053301|.529|
|4|.050781|.050733|.586|
|16|.041086|.040972|.708|
|64|.015672|.015821|.905|

At 16 the expected conditional variance estimate has CI [.040990,.041182]. Realized minus predicted risk −.000114 [−.000328,.000100]. For squared loss, conditioning on the raw observations decomposes any risk into expected posterior variance plus mean squared deviation from the conditional mean. R158 pooled mixture risk about .081 leaves room for improvement.

Self-audit. This is an informed benchmark using dynamic programming targets for all hypotheses, never a learned predictor. True labels index realized evaluation only. Uniform latent priors and shared permutation are crucial. No unknown-law generalization established. Additional views cost more. Test wider temporal spacing at fixed total transitions.
