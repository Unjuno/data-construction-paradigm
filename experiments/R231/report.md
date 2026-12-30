## Reversal augmentation — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Two independent draws 3.04 s, shared first 8192 rows 9.53 s. Extra costs .15 / 9.38 / 9.12 / 9.06 s, evaluation 7.89 s. Timers exclude indexing permutations and prior search. Each 8192 worlds costs 262144 triple observations. Augmenting adds encoding and fitting, independent doubling also adds observations.

|Strength|Original|Reversal|Wrong swap|Independent double|
|---|---|---|---|---|
|.35|.505661|.507660|.503497|.507455|
|.60|.515688|.520559|.509919|.520471|
|.85|.504552|.506432|.503767|.505733|

Reversal gain .001880 [.001236,.002525] vs original, .002665 vs wrong, .000699 [−.000093,.001491] vs double. Self-audit. Known reversal checked for all training strengths. Signs follow classifier convention, wrong swap is an intentionally invalid negative control. No test selection. Gains require raw counts to reverse before encoding. Test whether a derived transformation can achieve the same mapping after symbol compression.
