## Scale attribution — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup including dynamic programming 5.18 s, risk evaluation .027 s. Entries are original minus averaged MSE in millionths.

|Observation L|Metadata L|Target 16|Target 48|
|---|---|---|---|
|16|16|−59.75|−159.94|
|16|48|164.47|28.34|
|48|16|−60.53|−160.67|
|48|48|163.16|27.10|

Target-only and observation-plus-metadata changes both give signs opposite the hypothesis. Marginal changes averaged over six orders are −1.02 observation, +205.99 metadata, −118.13 target, summing to +86.85 millionths. Diagonal matches R197 within 1e-10.
Self-audit. Matched latent indices, identical coefficients, no new learning. Supplied metadata jointly changes inverse scale and orientation divided by scale, so neither factor alone is identified. Artificial interventions do not measure performance in a naturally mismatched system. The sign effect is numerically small. Split the two terms next.
