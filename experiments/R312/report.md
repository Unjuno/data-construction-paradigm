## R312 — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Mean MAE (columns contiguous and separated test)
|Training|Clean|Extension only|Both stages|
|---|---|---|---|
|Contiguous|.06871 / .08397|.05179 / .08107|.05163 / .08158|
|Separated|.08374 / .05920|.08201 / .05681|.07423 / .05149|
Separated extension gain .002385 (paired 95% CI .000877 to .003893), below .005. Search time over both sources .466/.787/.729 s. Each source uses 262144 training readings per seed and 16 per query. Wide support always has mass 4/N. Direct enumeration and contiguous checks passed. Common starts, detections and tie streams isolate support geometry. The two-hit rule was fixed and target scores computed after locking. Initialization appears more important for separated sites. Cross-shape penalties motivate testing mixtures on wholly excluded shapes.
