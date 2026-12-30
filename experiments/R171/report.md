## Unlabelled sharing strength — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Source fits 11.89 s, data 3.19 s, grouping and evaluation .20 s, references 1.84 s. Four spaced views per world, no auxiliary probes.

|Deployment|Fraction|Adaptive|Peer|Pooled|Half|Midpoint|
|---|---|---|---|---|---|---|
|Homogeneous|.863|.023277|.023376|.026074|.023729|.027952|
|IID|.040|.026092|.026706|.026086|.026248|.027928|

Paired gains over peer .000357 [.000296,.000417] and pooled .001396 [.001314,.001478], 97.5% intervals. Half gain .000304 exploratory.
Self-audit. Fits use endpoint labels. The variance rule uses unlabelled deployment histograms and human-specified group boundaries. Verified zero and perfect signal limits. No inference of unknown boundaries. Same inputs per comparison, partially overlapping deployments paired by seed. Pooled is slightly better on iid. Between-group variance need not be persistence variation. Test grouping by law alone.
