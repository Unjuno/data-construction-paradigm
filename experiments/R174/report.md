## Lower-tail check — PASS under empirical criterion
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Fits 12.24 s, data and ordering 1.50 s, evaluation .12 s, references 1.60 s.

|Grouping|Flagged fraction of groups|Rejections|Adaptive|Screened|
|---|---|---|---|---|
|Persistence|.00049|0/32|.023020|.023020|
|Random|0|0/32|.025984|.025984|
|Law|.19165|32/32|.053270|.026454|

Law gain .026817 [.024917,.028681]. Persistence empirical cost zero [0,0] because no observed rejection. Exact 95% rejection intervals [0,.109] for first two and [.891,1] for law. Prior variance check rejected none.
Self-audit. Only group formation uses law. New data reproduce a location shift missed by the earlier variance bound. Human threshold developed after seeing extreme failures. Constant-sample bootstrap cannot exclude unseen false positives. Partial law sorting could remain harmful without crossing the threshold.
