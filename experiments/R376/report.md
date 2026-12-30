## R376 — PASS on grid
Cloud CPU Python NumPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Verified all prior decisions. Lossy folds fell from 113 to 43 under free Brier reoptimization and to 46 under constrained refinement. Seven folds lacked any lossless choice at m+1. Neither policy increased held-out loss relative to baseline. Each required an extra fixed-length bit in 351 of 588 folds. Sum of regret numerators (denominator 77309411328 per fold) fell from 28604620800 to 3376972800 free and 4102272000 nested. Costs refer to encoding, with free decoder tables.

Refinement permits the old decoder to ignore distinctions. Free reoptimization need not preserve them. Absence of increases at the first increment does not prove monotonicity for later increments. Test every adjacent budget next.
