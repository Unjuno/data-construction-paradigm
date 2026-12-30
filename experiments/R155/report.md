## Marginal prediction — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 9.59 s and joint evaluation 9.81 s.

|Law|Weighted|Equal|Hard|Invariant|
|---|---|---|---|---|
|Local|.026621|.035744|.025043|.028834|
|Global|.022675|.018268|.026932|.022960|

Pooled gain over invariant .001249 [.000669,.001828] straddles margin. Exploratory gain over hard .001339 [.001060,.001619], equal .002358 [.002043,.002674].
Self-audit. Same target views and frozen ordinary predictor for the first three arms, distinct invariant model. No deployment outcome, latent variables or permutation enter weights. R153 draw simulates unused auxiliary data. Six calls use 96 transitions and up to 192 encoded bits versus 32 for one head, so compute and representation budget differ. Equal weighting wins on global and loses on local. Marginal scores assume independent views and may invent order in exchangeable samples. Test unsupervised shared mixture scoring at equal call count.
