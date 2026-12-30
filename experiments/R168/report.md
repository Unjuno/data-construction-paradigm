## Peer calibration — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 9.46 s, prediction data 1.53 s, peer audit .15 s, reference 1.02 s.

|Group size|Homogeneous MSE|Mixed MSE|
|---|---|---|
|4|.029210|.035086|
|16|.024651|.028609|
|64|.023386|.026725|
|256|.023003|.026235|

Midpoint minus peer at 64 homogeneous .004041 [.003333,.004749], mixed .000728 [.000186,.001271]. Informed linear interpolation .023683 homogeneous. 
Self-audit. Unlabelled peer observations available at prediction, excluding self, checked first group manually by direct mean. No extra acquisition for a batch needing all predictions, but latency and stationarity matter. Mixed 64 still improves over midpoint. Even homogeneous weights have MAE .153 against informed interpolation, which need not minimize prediction error. Compare a permutation preserving weight distribution and its mean to separate information from bias.
