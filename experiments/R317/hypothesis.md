## Calibration by observed position
H. Unlabeled location calibration reduces odd-all outer MAE by >.06 with 16 deployment panels.
T. R316 source seeds 317000–317063, same 27 held-out shapes and nine shifts. Each deployment cell shares shift and wide support. Draw independent uniform-width panels (one vs four sites, fair prior), metadata reliability .8, all 36 positions −16 through 19 probed twice. Nested 1/4/16 panels. Translate frozen odd-all schedule to align its mean site with mean detected position rounded to nearest integer, leave unchanged if silent. Compare unmodified, known-shift correction to +4, and unrelated-cell translation via cyclic shift permutation. Integrate fresh test queries exactly. Verify wrap-safe scoring. Report startup and per-query readings.
D. Paired t 95% interval unmodified minus calibrated at 16 over six external shifts wholly above .06 PASS, below FAIL else UNCERTAIN.
C. Centroids mix support and coordinate offset, and can be distorted by truncation or bad metadata. Calibration sees target observations and must be amortized.
U. No query labels or hidden shift used for learned translation. Additional controlled panels cost 72 readings each.
