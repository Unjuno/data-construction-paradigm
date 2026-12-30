## Continuous memory — PASS numerically
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Pipeline 11.58 s. CSV sentinel −1 means no corresponding interior root.

|Strength|Penalty at zero|Minimum derivative|Crossing q|
|---|---|---|---|
|.30|.000448|.000777|none|
|.45|.000250|.002064|none|
|.60|−.000492|.003441|.129534|
|.75|−.002484|.004965|.381736|
|.90|−.007281|.006641|.707345|

Each changed block has two transitions affine in q. Their four factors across disjoint unknown blocks give at most quartic dependence because the prediction error for a fixed tuple is independent of q. Global law and both references remain fixed. Interpolation residual below 4e-18 against R195 and three extra points per strength. Numerical derivative extrema strictly positive.
Self-audit. The continuous response concerns fixed predictors under an observation change alone. A positive penalty favors role averaging. Low strengths do not reach a role advantage even at zero retention. No universal monotonicity or guarantee for other horizons. Test larger and smaller horizons with unchanged coefficients.
