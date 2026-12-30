## R435 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Training 1.87 s and testing 1.76 s across shared arms excluding imports. Scores use R433 arm order.

Long MAE .036041 with one path, .028476 with 16, .027438 with exact probabilities and .030790 with pure change. Pure minus 16 was .002314 [.001813,.002816], one minus 16 .007566 [.005481,.009650] (97.5% paired). Single-path selection was worse than no search on average. Sixteen selected pure change 14/64 times, otherwise jump one. Mean simulated minus expected return −.000330 (SE .000694).

Per search 512 source laws and 32768 full calibration edges, plus 4096 or 65536 accelerated simulator ticks. A path's terminal return is independent of calibration edges conditional on its law. Test parameters are hidden until scoring. This establishes finite-label transfer under a supplied operator family, with considerable extra simulation. It leaves repeat sampling versus diverse laws at equal budget unresolved.
