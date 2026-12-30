## R303 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Independent paired improvement .01110 (95% CI .00881 to .01339). Pair/restart/first/single MAE .03736/.04846/.05543/.09070. Pair won 233, lost 97, tied 182. Median both .03796, 99th percentile .03850 vs .17667. Search .637 vs 1.077 s with R302 costs and controls.
Large restart failures drive much of the difference. Hidden +8 shift reversed mean ordering (.16433 vs .15949). These are training-seed results under one fixed simulator. Shifted tests were never used for per-seed selection. Next test mixed reference conventions on untrained offsets.
