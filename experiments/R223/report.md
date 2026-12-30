## Replicated selection — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. 8192 scores per budget. Exact source scoring 1.65 / 1.62 / 2.99 s at 2 / 3 / 8 views. Informed audit 3.66 s. Timings exclude common menu generation. First menu winners reproduced.

|Source views|.35 accuracy|.85 accuracy|
|---|---|---|
|2|.509779|.514138|
|3|.510301|.514873|
|8|.512591|.518276|

Paired eight minus three .002846 [.002055,.003637]. Winners identical in 22/64 menus. Eight loses on 5 pooled menus and 8 at .85. Self-audit. Same source candidates, no target objective used to choose. Variation is across menus only. Absolute gains modest and more source work consumed. Compare half the candidates at eight views next.
