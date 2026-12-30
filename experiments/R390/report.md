## R390 — FAIL
Cloud CPU NumPy SciPy, OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At 1/16 mixture and 512 scans the selected minus raw regret was .012358 [.011094,.013621], above the .003 tolerance. Of 256 paths, 155 used all shifts and only 28 used identity. Raw .021807, full averaging .035933, selected .034164, R387 maximum gate .023948. At 128 the difference favored selection by .018371 while at 2048 the excess was .000152. Descriptive reversal depends on sample size. At 1/8 the excess was .008736 at 128 and .002836 at 512.

Verified exact uniform values and nested samples. 256 source fits of 8192 labels each and 2048 full scans per law with shared prefixes. Up to 480 tests per decision. The maximum gate reused the external R387 null calibration. No test-law inputs to selection. A test of symmetry can fail to select the most useful amount of averaging. Probe continuous mixtures next.
