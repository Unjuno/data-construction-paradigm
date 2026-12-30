## R431 — FAIL
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 3.22 s with imports. Arms 0–5 are 16,32,48,64 change readings, jump-only and full respectively.

Pure change minus 48/16 MAE −.010872 [−.011696,−.010049]. Endpoint MAEs .058436, .043823, .042057, .031185, .039041, .021835. At 48/16 jump-two mass error fell from pure change .09150 to .08430 but rate error rose from .04336 to .05145. Clipping occurred 4.21%. Better mass estimates need not improve the endpoint.

Fixed 64 interventions, common schedule permutations and edges. Binary arms see only their designated bits. Full uses two bits per event. No future data enter allocation. Since return probability can increase with jump-two mass at fixed total rate while decreasing with total rate, estimating jump-one mass instead might reduce propagated error. Test this orientation directly.
