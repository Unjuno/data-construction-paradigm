## Regime-specific choice — PASS
Cloud CPU NumPy/SciPy. Run python check.py, OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. Independent L12 simulation at drift zero (50000 draws per law and regime) agreed with recursion to within .00311. Search 41.73 s, evaluation 5.75 s, reference 1.93 s. Seven probes per source world share innovations and one label, with 18432 source worlds per fit including validation.

|Persistence|Selected MSE|Fixed widest|Choices by views x spacing|
|---|---|---|---|
|.3|.026927|.028902|32 at 16x1|
|.6|.021572|.024527|7 at 8x2, 24 at 4x5, 1 at 2x11|
|.9|.029212|.029081|3 at 4x5, 29 at 2x11|

Mean selected .025903 vs widest .027503. Gain .001600 [.001249,.001951]. Best fixed by inspection 4x5 at .027210, exploratory gain .001306.
Self-audit. Common random numbers across regimes require pairing by seed. Separate models trained for each persistence with short hit labels, held-out validation and no deployment feedback. Variable temporal sampling helps on average but trails widest at .9. Search costs exceed a single fixed fit. No unseen-regime claim. Compare common versus conditional choice with identical search cost.
