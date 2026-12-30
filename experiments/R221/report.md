## Witness transfer — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Total 1.01 s. At 64 views 47905 count vectors per condition. Multinomial columns normalized, three-view tensor check and monotonic accuracy checks passed.

|Views|.35 accuracy 489 minus 172|.85 accuracy 489 minus 172|
|---|---|---|
|3|+.000082|−.000122|
|8|+.000938|−.000089|
|16|+.003031|+.000440|
|32|+.007974|+.001745|
|64|+.016934|+.003136|

At .85 and 64 the informed accuracies .548971 vs .545835 reverse the proposed direction. Self-audit. Both individual accuracies increase while their ordering changes. Fixed witness, no deployment reselection. The failure cannot be attributed to finite classifier training. This pair was selected for large opposite short-view margins, so it cannot quantify menu-wide usefulness. Test a new menu.
