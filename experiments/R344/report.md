## R344 — UNCERTAIN
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
All 8064 probability rows reproduced exactly. Duplicate MAE .067920 vs fine .067872 and single .067909. Control minus duplicate −.000048 [−.000159,.000062] and −.000011 [−.000098,.000077]. Neither interval establishes equivalence or a gain.

Against fine, duplicate corrected 633 directions but improved/tied/worsened risk in 116/442/75. The corrections contributed +.000086 to overall gain, outweighed in this sample by −.000135 from 437 new errors (49/274/114). Against single, 520 corrections (108/339/73) contributed +.000075 and 369 losses (40/246/83) −.000086. Orientation correctness is an imperfect proxy even with a fixed downstream evaluator.

Shared R343 observations, 4507872 additional ranker source readings per fit, 1920 calibration and 16 clean readings per query. Summed worker seconds 39.63 source, 68.60 fitting, 32.20 ranking both sides, 57.15 classifier replay excluding analytic scoring. Only calibration entered ranking. Reused deployments motivate measuring the perfect-direction ceiling relative to per-cell decisions.
