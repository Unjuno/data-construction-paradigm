## R429 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation and checks 11.44 s including imports. Raw totals cover 20 queries per trajectory.

Online minus random alignment fell from .25198 to .15207. Random minus online mixture MAE .000913 [.000733,.001093], endpoint MAE .000190 [.000151,.000229] (paired 95%). Endpoint MAEs were .026431 for constant, .010736 for full, .012690 for random and .012500 for online. Full remains strongest.

The decoder receives no candidate endpoints. True mixtures enter simulation and scoring only. All estimate columns undergo independent matrix powers. The first truth per query and batch agreed with the Fourier reference within 1e-12. This is estimation within a supplied Markov family with known mean rate and clock. The 64 versus 128 bit comparison assumes event transmission. If local aggregation is possible, two counts fit in 14 bits and suffice for the full estimate. Next test that competing interface and remove supplied mean rate.
