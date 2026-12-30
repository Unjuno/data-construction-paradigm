## Reversal prior — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Source draws 1.78 s. Greedy .40/.42/.35 s for 39944/44735/38804 candidates. R205 also evaluated unused equal-count random controls (1.31 s). Deployment scoring 2.27 s excluding draws.

|Map|True source TV|Posterior accuracy .45 / .75|
|---|---|---|
|Naive|.000955|.58386 / .62126|
|Reversal|.001898|.62523 / .66109|
|Wrong swap|.000965|.60424 / .62840|
|Initial|.000481|.55878 / .57643|
|Human bits|.003356|.69662 / .72486|

Reversal gain .04060 [.02572,.05548] vs naive and .02684 [.01256,.04112] vs wrong. Human bits still ahead .06758. Realized reversal .62628 / .66162.
Self-audit. Verified population antisymmetry, shared initial codes and no test routing. Candidate counts differ with stopping. The prior was specified by hand and likelihood uses known deployment laws. Next estimate which permutation exchanges the two classes from source data alone.
