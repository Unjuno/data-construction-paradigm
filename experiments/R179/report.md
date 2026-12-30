## Clock shift — PASS for transfer penalty
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 15.42 s for all three clock-specific fits with shared simulations, evaluation 4.51 s, references 2.28 s. Four triples per world under each design, 96 transitions. Source observations at each spacing use the same 12288 labels per endpoint.

|Grouping / spacing|Frozen|Only calibration matched|Only heads matched|Both matched|
|---|---|---|---|---|
|Persistence 1|.045787|.036750|.037053|.032942|
|Persistence 3|.026257|.026483|.026937|.026816|
|Persistence 5|.023432|.023432|.023432|.023432|
|.25 flips 1|.046533|.040458|.037456|.034660|
|.25 flips 3|.032702|.030002|.032685|.029850|
|.25 flips 5|.026286|.026286|.026286|.026286|

Persistence spacing-one penalty .012845 [.011592,.014098]. Frozen calibration rejects 32/32 under persistence and 0/32 under .25 law grouping there. Spacing three shows no consistent advantage to matching. 
Self-audit. Identical paths and targets, all spacing-five outputs match across arms and original histogram checked. Clock-specific controls receive additional source views. Frozen uses only spacing-five fits and calibration. No target outcome selects a model. Information lost by sampling may persist even after matching. Test unknown clock routing among known designs.
