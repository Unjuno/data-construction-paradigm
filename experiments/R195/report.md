## Strength-dependent sign boundary — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Run 12.55 s. First run 16.01 s retained as invalid_law_index.csv. Its law column was state modulo 2 (orientation), detected by global invariance assertion. Correct law is floor(state / 2) modulo 2. Recomputed losses agree within 1e-12. Corrected global invariance and R194 shared-cell checks pass.

Original minus averaged MSE, units 0.001. Positive favors averaging.

|Strength|1|2|3|4|5|Global only, all d|
|---|---|---|---|---|---|---|
|.30|.737|.522|.470|.455|.450|.632|
|.45|1.579|.738|.451|.337|.288|.666|
|.60|2.767|1.135|.384|.000275|−.208|.612|
|.75|3.816|1.663|.338|−.516|−1.087|.471|
|.90|3.163|1.604|.324|−.737|−1.624|.243|

Self-audit. Every tuple score within clipping range by additive extrema, so conditional quadratic moments suffice. All rows decline, but .30 and .45 never cross zero. Equal law weighting masks the local advantage at .45 spacing five (−.000089). No new learning from test labels. Clock shift changes only two local blocks. Determine if monotonicity survives extending effective persistence continuously, keeping other channels and targets fixed.
