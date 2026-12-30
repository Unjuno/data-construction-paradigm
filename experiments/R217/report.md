## Exchange intervention — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Replay setup 12.32 s includes .23 s of unused random search and greedy verification for all 32 seeds. The 12 new searches after identity used 15642 evaluations and .091 s. Test audit 1.82 s.

|Discovery with diverse classifier|.45|.60|.75|
|---|---|---|---|
|Single|.59448|.61981|.56235|
|Diverse replay|.54572|.57516|.52246|
|Diverse forced reversal|.56497|.60397|.53558|

Shifted gain .01619 [.00187,.03051] crosses .02. Corrected minus single −.02814 [−.05050,−.00577]. Self-audit. All 96 original scores reproduced exactly, unchanged maps verified for correct cases. Forced reversal also activates search. The remaining deficit cannot be attributed solely to exchange mistakes here. This diagnostic reuses test samples. Compare population class contrast and finite estimation under each source mix next.
