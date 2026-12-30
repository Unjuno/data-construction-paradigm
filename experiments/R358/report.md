## R358 — PASS (exploratory)
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
All R357 leaf validation scores reproduced. Estimated utility selected unit in all eight fits. Mean estimates for ascending strengths .48345/.50093/.49282/.48147/.46498/.42069. Mean fine schedule overlap also peaked at unit (5.802 of eight). Target MAE .067923 exactly reproduced the unit control vs .070174 leaf agreement. Paired gain .002250 [.001564,.002937].

No additional readings over R357. Worker seconds 24.36 base generation and fit, 124.17 selection including fine schedules, diagnostics and six greedy searches, 44.95 deployment excluding target generation and scoring. This replaces additional query labels with computation, not a total cost reduction. Existing query data trained the forest and estimated schedule success. Shared model bias and reused outcomes require fresh confirmation. Unit was explicitly in the grid.
