## Scaling — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Cumulative setup 29.20 / 108.56 s for 24576 / 98304 labels per seed, evaluation 7.67 s, references 2.14 s.

|Spacing|Role energy 1x / 4x|Original MSE 1x / 4x|Averaged MSE 1x / 4x|
|---|---|---|---|
|1|.002452 / .001070|.037964 / .034851|.033076 / .031633|
|3|.002376 / .000957|.033759 / .030875|.031509 / .030042|
|5|.002385 / .000953|.032513 / .029737|.031178 / .029746|

Mean energy reduction .001411 [.000991,.001831]. At 4x original minus averaged .003218 at 1, .000833 at 3, −.000009 [−.000096,.000078] at 5.
Self-audit. Common evaluation draws and nested training, scaled penalty, direct first fit and decomposition verified. Additional labels reduce sensitivity to roles but cannot establish the infinite-data direction. Matched spacing result inconclusive. R194 tests population moments.
