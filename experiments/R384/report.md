## R384 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At 512 scans nested regret .009946 raw vs .000446 averaged, gain .009500 [.008683,.010318]. Averaged free minus nested .000178 [.000138,.000217]. Averaged five .000347 still beat nested in the sample. At 8192, averaged nested .000083 vs five .000109. All population reward vectors verified invariant to averaging.

256 independent paths, same 8192 source labels and 8192 scans as R383 per path, no extra physical scans. Precomputing 16 permutations adds arithmetic but no independent observations. This deliberately exploits known uniform starts. Disturb that assumption without changing calibration to test whether an apparently effective construction becomes harmful.
