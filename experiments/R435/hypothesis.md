## Finite short trajectories
H. With 16 sampled trajectories per source law, Brier-selected sensing beats pure change by >.001 long-time MAE and improves over one-trajectory selection.
T. 64 independent searches with 512 source and 512 target laws each. R434 streams 43501 and 43502. Source label stream [43503,batch]. Simulate 16 independent eight-step paths at activation .25 per law, reuse first for single arm. Choose each arm by squared error against empirical return means (equivalent Brier ranking). Include exact Brier reference and pure change. Same R433 candidate pool. Check simulation mean discrepancy, report compute and selections.
D. Bonferroni paired 97.5% t intervals across search replicates for pure minus 16 and single minus 16 above .001 and zero PASS, either upper below FAIL else UNCERTAIN.
C. Noisy selection, Brier versus endpoint MAE mismatch. Short labels independent of intervention probes conditional on law. Extra paths cost 15 times the single budget in addition.
U. Known accelerated simulator, supplied dynamics family and long clock. No rare-event sampling from the slow clock.
