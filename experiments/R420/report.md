## R420 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation .86 s including imports.

Under half drift interleaving reduced MAE by .003192 [.002876,.003508]. Under parity drift blocking reduced it by .003240 [.002919,.003561] (paired 97.5%). Random balanced schedules yielded .004637 and .004597, full destinations .004164 and .004160, binary .008152. Neither deterministic ordering dominates.

Given the same 2048 source events, 255 candidate scores, and 64 deployment bits, dependence between probe propensity and schedule changes the signed count even at fixed jump mixture. Phase is hidden. Stationary target endpoints are supplied only for decoding. This deliberately constructs alignment failures, not an estimate of typical drift. Schedule metadata and random seed sharing are unpriced. Next learn a schedule from probe rates alone and test withheld drift patterns.
