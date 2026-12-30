## R399 — PASS (exploratory)
Cloud CPU NumPy SciPy scikit-learn. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. groups.csv is an incomplete 128-case attempt due to a premature end-of-file assertion inside the seed loop. Moved it after the loop. All non-timing fields of the prefix matched complete.csv, used exclusively for inference.
Subgroup .009349 vs constant .012999, learned .028999, supplied half-turn .009509. Gain .003650 [.003006,.004293]. Selected step 8 in 99/256 at h=2 and 256/255/255 of 256 at h=6/10/14 respectively. At h=6 subgroup .010492 vs learned .091253. At h=14 subgroup .005875 trailed constant .004665. Matched raw scores reproduced within 1e-12.

Shared R398 calibration codes and 512 scans per episode, no new labels. Test selection 1.119 s total excluding action evaluation. Half-turn is known only to the baseline. This result on one exact split could fail for slightly unequal masses. Test symmetry violations independently.
