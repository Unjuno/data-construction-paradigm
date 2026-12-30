## Extra-read confirmation — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation and scoring 9.25 s, shared cache. Learned and equal each use four triple accesses, ignoring uses three, all generate 96 transitions.

|Method|Spacing 3|Overall|
|---|---|---|
|Learned|.86556|.87592|
|Equal|.81982|.85107|
|Ignore|.85059|.86702|
|Previous batch|.86556|.87538|

Primary gains .04574 [.03672,.05475] vs equal and .01497 [.00802,.02193] vs ignore. Correctness differs on 11.80% and 6.22% respectively. Paired weights .172 and .183. Cyclic previous gain zero [−.00338,.00338].
Self-audit. Independent simulations, variance-only weights, paired read controls. Disagreements measure whether correctness changes, not all class switches. Benefits over the cheaper alternative are modest. Identification may not improve prediction if sensor mistakes have unequal costs. Test downstream loss with the same budget.
