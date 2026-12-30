## Source decision mismatch — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Computing source rule 1.80 s, target audit 3.43 s. Exact histogram enumeration, 6545 count vectors for 32 views.

|Policy|Target-informed .35 / .85|Source-rule .35 / .85|
|---|---|---|
|Staged|.512714 / .519235|.510813 / .507782|
|Direct 8|.509942 / .514976|.507784 / .504675|
|Direct 3|.512107 / .518291|.510079 / .506362|

Staged mismatch .006677 [.006067,.007287]. Source rule exceeds finite R226 by .004132 [.002118,.006146]. 
Self-audit. Signed class mass includes equal prior. On each non-tied disagreement the full absolute difference is lost, on source ties half. Identity and R225 values verified. Target law used for scoring only. The empirical gap is not a pure sample-size effect. Strength .85 dominates mismatch. Hold the sensor fixed and compare ways of combining source distributions.
