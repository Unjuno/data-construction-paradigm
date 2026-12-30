## Exact balance artifact — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 8.00 s, data 2.11 s, grouping .11 s, reference 1.04 s.

|Composition|Strength covariance|Peer|Pooled constant|Expected permutation|Group including self|
|---|---|---|---|---|---|
|Balanced|−.00035714|.027266|.026629|.027173|.027257|
|Independent|−.00000797|.027048|.026451|.027063|.027038|

Permutation gain balanced −.0000931 [−.0001178,−.0000685], iid .0000144 [−.0000148,.0000436]. Difference .0001075 [.0000714,.0001437]. In balanced groups the peer mean deviation from .6 equals minus the target deviation divided by 63. The covariance matches −.15²/63.
Self-audit. New fits and worlds, no strength metadata used by gate. Independent assignment and balanced subsets partially overlap, paired by seed. The iid interval does not establish equivalence. A small negative association from exact balancing is distinct from the larger penalty of variable weights vs a pooled constant under both mixtures. Next estimate whether sharing is warranted using unlabelled group statistics.
