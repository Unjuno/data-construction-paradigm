## Population limit — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Fit 1.01 s, evaluation 6.97 s including reference checks. Finite summation in floating point, no sampling intervals.

|Spacing|Role-aware|Swap average|Refit pooled|Original minus average|
|---|---|---|---|---|
|1|.033920|.031223|.031191|+.002697|
|3|.030089|.029694|.029692|+.000395|
|5|.029067|.029466|.029476|−.000399|

For each of 216 equally likely training states, add the conditional feature mean outer product plus independent categorical covariance contributions. Each block contributes a half histogram, hence a quarter covariance. Independent hit simulation conditional on state makes the expected response product the feature mean times passage probability. Verified selected moments by direct enumeration, L32 table against R158. Scored all 10000 category tuples per test state.
Self-audit. Population regression uses generator probabilities for diagnostic expectations. It is not a learned shortcut. Only source expectations determine coefficients. Temporal order inside each triple is removed. Fixed normalized regularization and training distribution matter. Estimation noise masks a matched-spacing advantage, but cannot alone explain harm under interval shift. Test where the sign changes.
