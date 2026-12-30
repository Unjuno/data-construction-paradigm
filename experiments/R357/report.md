## R357 — FAIL
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Every fit chose 1.5. Mean source leaf agreement .16064 vs unit .14714 and uniform grid expectation .12311. Target MAE selected .070174 vs duplicate .087828 and unit .067923. Duplicate minus selected .017655 [.016007,.019302] passed, unit minus selected −.002250 [−.003075,−.001426] failed. Preserving leaf identity did not preserve the best downstream choice.

Base source cost 3932160 readings per fit plus 245760 source calibration readings. No extra wide queries for selection. Summed worker seconds 22.92 fitting and generation, 2.02 selection, 126.45 evaluation of three unique arms excluding target generation and scoring. Selection and deployment used separate streams. No claim of label-free forest training. Compare a downstream estimate based on existing fine leaf distributions to the exact-leaf proxy.
