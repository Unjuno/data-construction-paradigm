## Context vs bias — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 9.86 s, prediction data 1.06 s, peer audit .06 s, reference 1.13 s.

|Grouping|Peer|Mean weight|Midpoint|Permuted|Weight mean / SD|
|---|---|---|---|---|---|
|Homogeneous|.023502|.026198|.027579|.029830|.351 / .225|
|Balanced mixed|.026809|.026200|.027579|.026705|.351 / .084|

Mean-control minus peer .002695 [.002506,.002885] homogeneous and −.000609 [−.000662,−.000555] balanced. Permutation minus peer .006328 and −.000104 respectively. Uniform permutation risk equals mean-weight loss plus population weight variance times mean squared prediction difference, checked against expanded moments.
Self-audit. Same examples and scores under both groupings, identical midpoint. No label use in weights. The constant uses full unlabelled evaluation inputs. Bias shift alone cannot explain homogeneous gain. Balanced mixed improvement over midpoint disappears against mean control. Excluding self from exactly balanced groups makes the opposite strength slightly more frequent among peers. Compare iid group composition before generalizing this harm.
