## R446 — UNCERTAIN
Cloud CPU Python NumPy SciPy mpmath scikit-learn. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Fit 1.35 s together, simulation 6.41 s including imports.

Long MAEs .014288 extremes, .014022 graded, .013854 fixed half. Extreme minus graded .000266 [.000056,.000477], half minus graded −.000168 [−.000401,.000064] (97.5%). Neither clears its threshold. Short differences .000272 and −.000180 have similar signs. Both source fixed rules chose half. Graded chose half on 2744/4096 cases versus 1461 for extremes.

Each arm uses 4096 source laws with 1024 probes and nine short scores per law, one 64-tree model. All decisions see observed differences only. Shared random draws isolate source distribution. Improvement could come from changing action frequencies alone. Compare matched-frequency reassignment within each held-out stratum on new data.
