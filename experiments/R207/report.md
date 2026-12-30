## Repeat allocation — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. At fixed 262144 triples per class the effective independent world count varies. Direct distinct-pair checks passed.

|Views|Worlds/class|Greedy apparent / true TV|Greedy accuracy|Random search|Generation s|Candidates per method|
|---|---|---|---|---|---|---|
|2|131072|.01154 / .00061|.57385|.56579|13.81|41258|
|16|16384|.00820 / .00116|.60659|.59124|2.85|43919|
|64|4096|.00921 / .00122|.61822|.57153|.99|38972|

Greedy search .77 s, random .78 s, inference 1.86 s. Count generation timings reflect multinomial simulation only. Primary 16 minus 2 .03274 [.01198,.05351] crosses .02. Exploratory 64 minus 2 .04437 [.02850,.06024].
Self-audit. Identical total observation counts and initial maps, independent source draws across budgets, common deployment. Number of candidate evaluations depends on stopping and number of world labels differs. No proof of optimal repeat count. Confirm the 64 result with a faster but distributionally identical direct joint draw for the two-view comparator.
