## Metadata separation — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. References and fit 6.22 s, scoring .14 s. All eight shared cells match R198 to 1e-10.

|Factor|Contribution to change in role penalty (millionths)|
|---|---:|
|Observation distribution|−1.015|
|Inverse scale|205.869|
|Orientation scaling|.122|
|Passage target|−118.128|

Absolute contribution difference .00020575 vs .00005 criterion. Matched original / averaged MSE .022641 / .022701 at 16 and .027374 / .027347 at 48. Per-state MSE for all interventions in split.csv.
Self-audit. Orientation sign never changed. Small attribution concerns its denominator only. Inputs include scale by design, so this is not evidence the model learned elapsed time. Stop subdividing metadata and return to unseen sensor mechanisms. Test whether inter-read dependence matters after matching both gap marginals.
