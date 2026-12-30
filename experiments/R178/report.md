## Group size shift — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 18.66 s, scoring 1.66 s, reference 1.03 s.

|Grouping, n=8|Frozen rejects|Corrected rejects|Frozen MSE|Corrected MSE|
|---|---|---|---|---|
|Persistence|30/32|0/32|.026003|.024706|
|.25 flips|32/32|32/32|.026102|.026102|
|.40 flips|32/32|0/32|.026057|.026214|

Persistence gain .001298 [.001143,.001453]. At n=16 rejections dropped from 4 to 0, no change at 32,64,128. At .40 and n=8 gain −.000157 [−.000192,−.000122].
Self-audit. Corrected statistic subtracts mean within-group sample covariance divided by group size, equivalent to removing same-world products under exchangeability. Aggregate data and cutoff fixed. Raw covariance verified against R177. Weak sorting remains harmful and noise had accidentally prevented it. Check transfer of source moments to unseen read spacings.
