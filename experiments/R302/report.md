## R302 — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Pair/restart/first/single MAE .03739/.04539/.05543/.08574. Restart minus pair .00799 (95% CI .00328 to .01270) straddles .005. Shifted .16430/.16017/.14368/.14880, showing sensitivity despite strong training hits .79082/.74540/.68751/.51862. Pair search .109 s vs restart .145 s excluding shared 262144 readings per seed. Logical candidate counts 661 vs 684 plus three final scores. Vectorized operations also evaluate redundant entries.
Same source panels and independent tie draws. No test selection. The observed gain is not established above threshold. One larger independent confirmation is warranted by the interval. Investigate registration shift separately.
