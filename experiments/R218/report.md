## Population objective intervention — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Tables .04 s, generation 4.37 s, greedy 1.06 s, unused random controls .94 s, fits 19.59 s, test generation .58 s, inference 5.03 s.

|Discovery|Candidates|Population TV|Mean estimation error (Frobenius)|Accuracy .45 / .6 / .75|
|---|---|---|---|---|
|Single empirical|43685|.003458|.000701|.59058 / .62326 / .56577|
|Diverse empirical|41255|.001575|.000643|.54071 / .57825 / .50949|
|Single exact|37205|.003458|0|.65219 / .67853 / .60629|
|Diverse exact|37205|.001575|0|.65219 / .67853 / .60629|

Primary interaction .05307 [.03467,.07147]. Empirical diversity cost .05307. Exact difference zero for all seeds, no t interval (initial analysis produced a SciPy zero-scale warning, now explicitly flagged).
Self-audit. Matched classifier and test data, exact source probabilities only used to optimize and audit maps. An oracle exchange is imposed throughout. Diversity reduces signal magnitude despite slightly smaller absolute estimation error. Equal exact performance does not establish equivalent objectives. Check if the full population matrices differ only by a scalar.
