## Intermediate transfer — PASS
Cloud CPU NumPy/SciPy. Run python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. Independent hit simulation vs recursion within .00435 at L12 and zero drift. Search 26.31 s, reference 1.00 s, audit 3.85 s. Two source regimes each with seven designs and 18432 source worlds per seed. Deployment uses one design and two predictor evaluations.

|Held-out persistence|Nearest|Common|Opposite|Fixed 4x5|
|---|---|---|---|---|
|.45|.024206|.024283|.025466|.024060|
|.75|.023679|.026099|.029667|.023226|

Mean advantage over common .001249 [.000568,.001930]. Opposite minus nearest .003624. Fixed 4x5 minus nearest −.000300 [−.000845,.000246], inconclusive.
Self-audit. Fresh strengths within this pipeline. Neither shifted examples nor test outcomes enter selection. Known persistence determines routing and interpolation. Matched prediction calls and source costs. Gains mainly at .75, no clear superiority to fixed 4x5. Test hidden persistence with independent unlabelled probes.
