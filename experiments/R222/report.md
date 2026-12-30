## Menu transfer — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Source exact search .162 s, target audit 2.65 s. All 128 maps scored per setting. Inversions use margins above 1e-12 among 8128 pairs.

|Target|Source views|Spearman|Inverted fraction|Winner|Accuracy|Regret|
|---|---|---|---|---|---|---|
|.35|2|.7551|.2062|112|.511099|.001227|
|.35|3|.8405|.1708|112|.511099|.001227|
|.35|8|.9471|.0971|39|.512325|0|
|.85|2|.6931|.2496|112|.509709|.006269|
|.85|3|.7835|.2093|112|.509709|.006269|
|.85|8|.8779|.1499|39|.512672|.003306|

Self-audit. Source winners frozen before target calculation. Informed ceiling at .85 was .515978 (map 100), so high correlation does not imply strong absolute discrimination. The two selected winners differ at eight reads but the comparison involves only one random menu. Test independent menus. No classifier transfer inferred.
