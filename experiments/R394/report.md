## R394 — FAIL
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Both codes first incur loss strictly above 1/25, not below 1/32. At 1/25 actions tie. Block 4 switches from mask 15 (sites 0,1,2,3) to a competitor 2115 (0,1,6,11). Its uniform deficit 471859200 and point advantage 11324620800 yield deficit/(deficit+advantage)=1/25. For each block the best action restricted to uniform maximizers is a single line for all positive mixture weights, because these actions have the same intercept. The first competitor crossing therefore determines onset. Verified all 221 block-grid cases against R393. Other nested blocks cross later, from 5/29 to 13/17.

These are population action changes under known mixtures. No finite-data detection claim. Test a scan-derived shrinkage strength next.
