## Conditional identifiability — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 9.65 s, draw and references 2.45 s, both alignments .96 s, five predictions and scoring 3.18 s.

|Law|Center own / auxiliary|Own MSE|Auxiliary|Raw|Informed|Invariant|
|---|---|---|---|---|---|---|
|Local|.849 / .617|.024303|.034372|.040943|.025355|.028252|
|Global|.332 / .619|.026954|.020173|.020200|.020160|.022558|

Center difference .51712 [.51457,.51968]. The global mixture of constant triples and iid triples is exchangeable conditional on drift, so each hidden center has equal likelihood for any number of views. External triples sample independent mixed worlds sharing the permutation (96 extra transitions). Informed pooled risk matches integrated R152 within .0004.

Self-audit. The label-free choice uses the same 96 transitions as prediction. No law, drift, hit or future input. Known L and orientation shared. The result directly tests observation transfer under two fixed mechanisms, with no guarantee of law discovery. Global accuracy at chance alone cannot explain the extra .00675 MSE over raw since a fixed permutation preserves the law. Selection on the prediction sample may distort frequencies, also explaining apparent local improvement over informed. Test independent matched calibration with equal total observations and same latent state.
