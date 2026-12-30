## Unlabelled extra-read weight — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Joint data and evaluation 1.42 s. Four reads for learned and equal, three for ignore, 96 transitions each.

|Rule|Spacing 1|3|5|Overall|
|---|---|---|---|---|
|Learned|1|.85156|.75977|.87044|
|Ignore|1|.83105|.75293|.86133|
|Equal|1|.81641|.73438|.85026|
|Previous|1|.85254|.75977|.87077|

At spacing three the mean learned weights are .174 and .184. Gain over equal .03516 [.01341,.05690], over ignoring .02051 [−.00005,.04107], over cyclic previous −.00098 [−.00768,.00573].
Self-audit. Variance minimization is checked against ignoring for every contrast. Only prediction uses learned weights. No target labels enter the fit. A lower empirical variance need not improve classification. The primary interval straddles .02. Replicate at higher precision and test the cheaper control explicitly.
