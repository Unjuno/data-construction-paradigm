## R281 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At .35 frozen .020507 vs matched fixed .019875, paired gain .000632 (95% CI .000567 to .000698). Informed fixed .021381. At .55 the gain interval spans zero. At .75 learned .010965 vs fixed .011244, loss .000278. Informed decoding of the same selected routes .016272 vs optimal .016309. Training .039 s and audit .431 s excluding source setup.
The reversal is exploratory and primarily consistent with poor terminal decoding. Target-informed performance is diagnostic. Neither deployed policy knows the target noise. Next test decoder-only adaptation using unlabeled agreement to simulate extra replacement on source tables.
