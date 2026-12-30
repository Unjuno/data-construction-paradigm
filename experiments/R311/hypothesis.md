## Expected artificial positives
H. At 5% noise, analytically averaging the candidate objective retains >.01 intermediate MAE gain vs clean greedy.
T. Fresh 256 seeds 311000–311255. R310 panels and shared tie stream. Compare clean, sampled .05, expected .05, expected initialization only and expected extension only. For initial pairs score expected joint detection; for extension compare conditional probabilities of reaching two hits after the new column. Validate ranking formula by exact small-row enumeration. Score all R310 shifts. Record search times.
D. Seed t 95% interval clean minus fully expected intermediate MAE wholly above .01 PASS, below FAIL else UNCERTAIN.
C. Selection depends on realized noise and integrating the objective may remove useful exploration. This is not the expectation of the final selected schedule.
U. Known event template, no additional training data; expectation applies to independent false positives only.
