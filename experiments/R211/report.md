## World signatures — PASS
Cloud CPU NumPy/SciPy. Run python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. Draws 5.52 s, pair comparisons .58 s, random Fourier comparisons 168.36 s for both conditions. Check verifies slot permutations on synthetic histograms and corresponding projection transformations.

|Rule|Reversal correct|Identity correct|Exact 95% interval for each|
|---|---|---|---|
|Pair matrix|70/96|70/96|.629–.815|
|Nonlinear|96/96|96/96|.962–1|

Paired reversal gain .27083 [.18032,.36135]. All pair errors swap identity and reversal. Self-audit. Same samples and full candidate set, shared projection directions across classes. The nonlinear rule sees within-world histogram structure beyond pair moments. Perfect sampled results do not imply universal recovery. This task uses known classes, 64 views per world and no downstream evaluation. Compare fewer features and direct code search next.
