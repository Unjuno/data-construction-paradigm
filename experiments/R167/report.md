## Own-view interpolation — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Only fixed-design heads replayed, checked both against R165 on first seed. Setup 9.12 s, audit 1.06 s, reference 1.05 s. No extra probes.

|Persistence / law|Mean weight|Own|Midpoint|Informed|Shift|
|---|---|---|---|---|---|
|.45 local|.083|.029128|.024023|.021852|.036720|
|.45 global|.538|.032659|.040054|.026102|.036232|
|.75 local|.213|.058079|.027012|.019336|.043525|
|.75 global|.863|.025384|.017892|.026879|.023541|

Pooled own .036331 vs midpoint .027242. Midpoint minus own −.009089 [−.010312,−.007866]. Shift minus own −.001314 [−.002434,−.000194].
Self-audit. Equality computed exactly from the same histogram without law tags. The average changes substantially across laws at fixed persistence. Own scoring sometimes helps but hurts .75 local most. Shift preserves empirical weight distribution while breaking same-world coupling. No direct labels or test normalization. Check whether independent peers reduce noise without extra acquisition.
