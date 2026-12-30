## Exchange discovery — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Sampling and distance calculations 2.23 s. Selected / naive / oracle 57889 / 82636 / 89302 candidate scores (.33 / .43 / .42 s), unused random comparisons 1.32 s, inference 2.10 s. Identity gives zero projected matrix, retaining initialization.

|Worlds per class|Correct /64|Exact 95% interval|
|---|---|---|
|64|34|.402–.657|
|256|32|.372–.628|
|1024|39|.479–.729|
|4096|41|.511–.757|

All mistakes were identity. Population Frobenius distances 8.12e−18 reversal, .000423 identity and >.019 for the other four. Selected / naive / oracle posterior accuracy .6034 / .5957 / .6347 at .45 and .6291 / .6276 / .6675 at .75.
Self-audit. Candidate family given, no deployment data used in discovery. Population lookup only checks design. Pair aggregation may discard variation in world-level distributions. Excluding identity would conceal the ambiguity. Compare nonlinear signatures of full world histograms.
