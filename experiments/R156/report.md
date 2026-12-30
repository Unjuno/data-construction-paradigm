## Shared mixture — FAIL at specified margin
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup including EM 12.43 s, evaluation 9.54 s.

|Law|Single|Equal|Mixture|
|---|---|---|---|
|Local|.026695|.035839|.027659|
|Global|.022641|.018222|.020908|

Gain .000384 [.000310,.000459] excludes .0005. Source absolute difference of mean component responsibility by law .577 (in sample). 
Self-audit. Only training bags enter EM. Law tags used after fitting solely for separation audit. Six inverse predictions held fixed and shared, unused auxiliary simulation included in timing. The learned distribution distinguishes some contexts but component identity need not encode law alone. Local degradation offsets global gain. This refutes the specified effect size, leaves smaller gains plausible and says little about novel dynamics. Independently replicate the sign reversal with fresh models.
