## Crossed transfer gap — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Replay 24.35 s, test draws 1.96 s, inference 10.56 s, audit 3.57 s. R213 code replay checked.

|Scale|Strength|Auto 64 / 256|Informed posterior 64 / 256|Human source rule 64 / 256|
|---|---|---|---|---|
|12|.45|.5457 / .5945|.5556 / .6337|.5574 / .5965|
|12|.60|.5691 / .6315|.5727 / .6623|.6194 / .7131|
|12|.75|.5387 / .5673|.5698 / .6627|.5523 / .5790|
|32|.45|.5485 / .5913|.5562 / .6369|.5609 / .5945|
|32|.60|.5715 / .6345|.5745 / .6651|.6235 / .7133|
|32|.75|.5406 / .5655|.5704 / .6666|.5536 / .5818|

Primary gap increase .07050 [.05937,.08163]. Realized informed accuracy .6614 to .6673 at those two cells. Self-audit. Reused source fits, nested counts and matched latent indices. Strength and count interact, scale differences small in these cells. Neither labels nor evaluation likelihood guide transfer. Test a broader source curriculum while holding labeled exposure fixed.
