## Population ridge — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. R229 replay plus common feature construction 25.43 s, integrated training 6.91 s, target likelihood and scoring 1.67 s. Excludes previous menu search and reporting. Solver residual and R229 checks passed. Source squared error on ±1 labels drops from .995074 to .991003 single and 1.002481 to .997783 diverse.

|Target|Finite diverse|Population diverse|Exact diverse decision|Population single|
|---|---|---|---|---|
|.35|.506308|.511505|.511701|.510736|
|.60|.516857|.530030|.530088|.530973|
|.85|.504450|.512119|.513484|.505816|

Primary gain .007669 [.006408,.008929]. Remaining mean gap to exact mixture rule .001365 at .85. The mixture weights reflect actual counts, slightly different from R228 equal weights.
Self-audit. Same directions and penalty. Source expectations remove finite training variation from both feature covariance and label association. The simulator supplies those expectations and is not a free training method. Test finite augmentation by source reversal, which requires raw access and known symmetry.
