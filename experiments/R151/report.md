## R151 optimizing short supervised blend weights
UNCERTAIN. Reuse minus fitted .0000491 [−.0000416,.0001397]. Fitted mean .024333 vs reuse .024382. Aligned gains .0002113 but scrambled loses .0001132. Linear mixture crossover .6512 scrambled, descriptive. Mean seed worst .025534 fitted vs .025429 reused. Constant minus fitted .000102 [.000049,.000156]. Mean fitted endpoints .2584 and .6522. No equivalence established.

Self-audit. Same 4096 worlds yield two condition views per world with a common short label. The solver receives neither sensor ID nor test losses. Grid checks passed. Both presence of the two alternatives and their equal weighting are designed. Per-view scrambling is destructive. A coherent permutation shared by all views is reversible but might be unidentifiable. Test this before assuming a robust blend is appropriate.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. fit.csv setup 7.321 s, source simulation and predictions 1.872 s, solver .032 s, test 2.194 s. Extra per seed 4096 times (96+144) = 983040 training transitions. Deployment 96 transitions, 64 slots and precompression access as R150.
