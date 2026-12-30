## Crossed diversity — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Source draws 4.36 s. Single / diverse discovery 3.90 / 3.83 s including unused R205 random comparisons, greedy evaluations 42473 / 24977. Classifier fitting 18.95 s, test generation .64 s, inference 5.25 s.

|Discovery / classifier|.45|.60|.75|
|---|---|---|---|
|Single / single|.59384|.62549|.56552|
|Single / diverse|.59448|.61981|.56235|
|Diverse / single|.54446|.58466|.53094|
|Diverse / diverse|.54572|.57516|.52246|

Shifted discovery effect with diverse classifier −.04433 [−.06377,−.02488], single classifier −.04198. Interaction −.00235 [−.00961,.00491]. Reversal recovery falls 32 to 20, identity-control success 32 to 24.
Self-audit. Matched counts, labels and random directions. Identity selection skips search, so exposure matching does not ensure equal optimization costs. Discovery degradation could arise from exchange inference or the projected search statistic. Replay with forced reversal as an oracle intervention.
