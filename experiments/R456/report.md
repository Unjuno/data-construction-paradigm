## R456 — PASS
Cloud CPU Python NumPy SciPy mpmath. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 1.61 s including imports.

Cycling equality saved .031358 [.030513,.032204] endpoint TV versus fixed zero but lost .032377 [.031814,.032940] to 160 full reports (97.5%). Mean endpoint TV uniform .102456, fixed .097806, cycling .066447, Hadamard .059646, 160 full .034071 and 640 full .016886. Active TV had the same ranking. Both analytic inversion checks passed.

Fixed and cycling use 640 binary observations. Hadamard uses 630 with a shared schedule. Full access consumes 640 or 2560 bits at four bits per observation. Local aggregation changes the comparison, since 16 ten-bit histogram counters can describe all 640 draws. The binary schedule spreads utility across destinations but the empirical comparison includes estimator choices. Next separate noise shrinkage from schedule quality using independent source learning.
