## R375 — FAIL
Cloud CPU Python NumPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
All 588 source candidate sets and regrets reproduced. Brier minimization missed five of nine ambiguous folds, four with a strict preference and lossless alternative. For gaps 2 and 3, prior 1/4, threshold two held out, 2355/14012 beats 699/3836 in Brier risk yet loses 13363200/77309411328 utility relative to the other code. Gaps 4 and 5 at equal prior tied at 227/1232 with unequal utility.

Mean excess vs best minimal code (equal fold weights) .00002825 chosen, .00002306 canonical, .00002031 reverse and .00002996 uniform. Reverse is descriptive, not a recommended policy. Exact selection used class likelihoods and source optima only. No test fitting or generalization outside the grid. Next expand the code budget.
