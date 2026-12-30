## Empirical discovery — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 1.62 s including oracle search, inference 4.72 s. Pair draws .039 s. Greedy and random each scored 41378 / 42713 candidates summed across seeds, .453 / .570 s respectively.

|Pairs per class|Greedy apparent TV|Greedy true TV|Initial / greedy / random accuracy|
|---|---|---|---|
|16384|.033026|.000525|.56054 / .56799 / .56909|
|131072|.011436|.000613|.56054 / .56979 / .56896|

Large-budget gain .00925 [−.00929,.02780]. Population greedy .68590, prescribed bits .70840. Realized greedy .56898 at large budget. Self-audit. Symmetrized class pairs are drawn from source only. Selection greatly overstates separation even at 262144 triples per class. More repeated views per world allow averaging pair statistics but reduce independent world count. Deployment likelihood remains informed. No assertion that all empirical search fails.
