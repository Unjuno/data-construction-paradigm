## R440 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 1.69 s including imports.

At 16 the frozen grouping beat rows by .016203 [.014452,.017954]. At 1024 it lost by .010687 [.009939,.011436] (97.5%). Opposite versus row MAEs .02746 vs .02930 at 64 and .02065 vs .01468 at 256. No exact crossover inferred. Population opposite and pooled predictions agreed to 1e-12. Their MAE .016544 hides strong heterogeneity. Signed errors by phase were .00570, .05090, −.00243, −.00359 and absolute errors .00570, .05090, .00470, .00530.

Each arm shares 4n draws. True row probabilities enter only the evaluator. The misspecified partition stabilizes noisy estimates but erases state information needed at fixed start. More data expose this limitation. Next infer the partition using observed displacements without long-time labels.
