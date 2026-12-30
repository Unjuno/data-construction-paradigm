## R99 information for acting versus decoding
PASS. With accuracy .90, the best fixed and signal-only allocations each gave 2.096210 millionths vs 2.055972 adaptive. Gain .040238 millionths, above .01. Full policy chose four with probability .72709. No switching gain at .50,.60,.75. At perfect accuracy gain over fixed .135515 and over diagnostic-only .030728 millionths.

Self-audit. The signal alone is independent of rate, although it changes how observations should be interpreted. Both fixed continuations receive it at decoding. At .90 the action needs the interaction with prefix history to improve. Enumeration checked prior marginals, conditional mass and .50 replay. This designed signal explicitly reveals noisy family identity. Its availability is the key weakness. Next construct a diagnostic from unlabeled short histories.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. diagnostic.csv includes all actions and joint probabilities with prefix index matching R98 rows. .486 s including output between conditions. Each deployment uses 320 transitions and one extra bit. No production cost assigned to this hypothetical bit.
