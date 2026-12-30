## R403 — PASS
Cloud CPU Python NumPy SciPy scikit-learn. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
512 independent paths confirmed equal-weight gain .001312 [.000898,.001726] and j=6 interaction .011980 [.010920,.013039]. This confirms a positive mean, not the earlier .001 margin. Gate .018198 vs validation .016886. For prevalence p of 6:2 imbalance and equal remaining weights, empirical gain is −.001084 + .011980 p. Its estimated zero is .09048. At p=0 gain −.001084 [−.001463,−.000705], at .1 +.000114 [−.000245,.000473], at .2 +.001312, at .5 +.004906. These are scenarios with pointwise descriptive intervals. The estimated crossing is not universal.

512 scans per law, 8192 source labels per path. Measured selection 23.364 s validation, 3.139 s gate. Data splits and all action comparisons were paired. Law prevalence entered only aggregation. Changing separation tests whether the half-turn family is too restrictive.
