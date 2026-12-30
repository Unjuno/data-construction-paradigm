## Spacing — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup .68 s and scoring including block assembly 6.46 s excluding common random draws.

|Views|Spacing|Posterior variance|MSE|Law accuracy|
|---|---|---|---|---|
|16|1|.041084|.041255|.704|
|8|1|.047421|.047599|.634|
|8|2|.037005|.036944|.752|
|4|1|.050806|.050927|.586|
|4|5|.027302|.027332|.827|
|2|1|.052535|.052667|.552|
|2|11|.024001|.023899|.865|

Baseline minus spacing five .013782 [.013622,.013943]. Same four blocks with adjacent reads minus spacing five .023504 [.023340,.023668].
Self-audit. Local transition powers checked against matrix products. Global all-repeat or independent sampling is spacing invariant. Common innovations across designs and full blocks preserve 96 transitions, unused positions included. No labels drive spacing. Fewer reads can improve identifiability at fixed cost. This concerns raw information under a known simulator, and the best observed spacing is exploratory. Test learned selection using short hits without supplying conditional probabilities.
