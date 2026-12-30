## R432 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 4.16 s with imports. c1–c6 correspond to clipping in paired order by allocation.

At 48/16 the jump-one detector reduced MAE by .011048 [.010327,.011770] over jump-two. Its MAE .030497 was close to pure change .030471. At 32/32 jump-one achieved .026941, an exploratory improvement requiring replication. Mean absolute endpoint rate sensitivity was .286959 at fixed jump-one mass versus .576584 at fixed jump-two mass. Clipping at 48/16 was .0397 and .0377. These diagnostics support error propagation as one explanation, without isolating curvature and covariance.

Same observations and 64-bit budget, paired schedule, no target values used in decoding. True-parameter derivatives were evaluation-only. The orientation was human proposed. Next let a machine choose orientation and allocation from short-time source tasks, then freeze for a long horizon.
