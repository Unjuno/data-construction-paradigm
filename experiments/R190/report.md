## Integrated reference prediction — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Shared simulation and setup 23.81 s, scoring 5.57 s, references 1.84 s. 96 transitions per world. Two reads for fixed two and four for all others. Routing trains at three spacings, each pooled model only at five with its own reference arrangement.

|Policy|1|3|5|Mean MSE|
|---|---|---|---|---|
|Routing|.035531|.033497|.031408|.033479|
|Fixed two|.035576|.031865|.030819|.032753|
|Shared integration|.033116|.032147|.031910|.032391|
|Disjoint integration|.032641|.031133|.030883|.031552|
|Fixed four|.034774|.030000|.028878|.031217|

Routing minus shared .001088 [.000781,.001394]. Shared minus disjoint .000839 [.000472,.001205]. Four minus disjoint −.000335 [−.000582,−.000088].
Self-audit. Each arm scores identical targets and paths, histogram entries verified against individual codes. Pooling beats routing but does not establish synergy. Fixed four loses at spacing one and wins at three and five. Disjoint allocation also changes channel dependence. Test preserving channel identity against a dimension-matched random partition.
