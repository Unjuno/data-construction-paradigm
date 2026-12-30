## R362 — PASS (exploratory)
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Cycling, uniform, weighted and fixed top ten MAE .093850/.094057/.087879/.108954. Cycling minus weighted .005971 [.002311,.009630], uniform minus weighted .006178 [.004145,.008212]. Mean positives 5.69/5.77/7.80/10.81 with 60/58.13/48.50/10 distinct sites. Fixed top ten maximized positive count here yet had the worst risk. This is not a causal separation of coverage and counts.

All masks sampled ten sites per row, all cycling risks matched. Same R361 source, 320 nominal calibration reads plus 16 per query. Summed worker seconds 8.08 source, 10.63 fit, .033 allocation, 20.81 common, 137.32 search excluding evaluation. No target labels for scheduling. Reuse and the mismatch between masked target and fine source motivate independent matched training.
