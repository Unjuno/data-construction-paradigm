## Frozen fallback — PASS under empirical criterion
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup including repeated source calibration 21.38 s, ordering and evaluation .36 s, references 1.60 s. Early analysis rejected incomplete CSV at 83 rows, final checks used 192.

|Grouping or tag flip|Reject /32|Screened|Old tail|Pooled|
|---|---|---|---|---|
|Persistence|0|.023092|.023092|.026001|
|0|32|.026494|.026494|.026494|
|.10|32|.026113|.044867|.026113|
|.25|32|.026005|.033396|.026005|
|.40|0|.026703|.026703|.025999|
|.50|0|.026003|.026003|.025999|

Primary .25 gain .007392 [.006933,.007869]. Persistence cost zero, empirical [0,0]. Exact 95% rejection intervals [0,.109] for 0/32 and [.891,1] for 32/32. Self-audit. Source line and score use observed moments only. Same worlds reordered, midpoint invariant. Known group boundaries and deployment-wide access required. Weaker .40 contamination still slips through. Check size dependence of covariance from sampling noise.
