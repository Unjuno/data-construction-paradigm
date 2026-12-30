## Matched search — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Shared search 42.95 s, reference 1.60 s, evaluation 6.13 s. Same 21 fits per seed and seven probe designs per regime for both policies.

|Persistence|Common|Conditional|
|---|---|---|
|.3|.027579|.027022|
|.6|.022365|.021887|
|.9|.036679|.029609|

Common counts 6 adjacent 16, 7 spaced 8, 17 spaced 4, 2 widest. Pooled common .028874 minus conditional .026173 gives .002702 [.001948,.003456]. Gains over fixed 4x5, uniform and widest .001095, .006651 and .001335.
Self-audit. Both policies retain matched predictor weights for each regime and differ only in choosing a schedule from source validation. Test outcomes excluded from routing. Most gain comes from .9 and the common selector trails fixed 4x5, consistent with noisy validation. It remains unclear whether this benefit transfers without matched training data. Test held-out intermediate values with known specification.
