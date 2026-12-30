## R348 — PASS (exploratory)
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Nested 4/16/64 wide queries gave MAE .067487/.067176/.067093 with direction agreements .69874/.73016/.74487. Direction regression .067527. Full minus 16 difference −.000083 [−.000168,.000002] passes the −.0002 lower limit. Direction minus 16 .000351 [.000182,.000519]. All full predictions and risks reproduced.

Mean incremental readings equivalent to 75000/300000/1200000 beyond common 4510272 rank source and 1966080 pooled source readings. Actually generated all 64. Worker seconds 77.54 ranking setup and fit, 39.78 source preparation, 29.33 three fits, 14.95 deployment excluding scoring. No runtime speedup claimed. Only paired prefixes changed. Fixed two-way restoration still constrains discovery. Next construct query layouts directly from empirical source detection patterns.
