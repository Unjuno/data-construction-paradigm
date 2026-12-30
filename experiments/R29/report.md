## R29 attribution of the reversal
PASS. For root minus proportional at 1024, offset contamination contributes +.00036902 and IID parity grouping −.00006127. At 1048576 they contribute +.00004374 and −.00007806. The respective interaction contrasts are 6.41e-7 and 3.47e-9. Both intervention orders preserve the qualitative ordering. Maximum residual, baseline mismatch, reconstruction or R28 replay error 1.78e-15.

The common baseline counts all IID flips and eliminates all offset repeated-pair events. Adding either mechanism changes the observation likelihood and the corresponding optimal decoder. Each attribution averages its marginal effect over both orders. At long duration the proportional window sacrifices more IID information than it saves by reducing offset events.

Self-audit. These diagnostics depend on law membership and cannot be used directly as sensors. This is an attribution convention, not proof of a unique causal mechanism. Next test a physically accessible alternative using deliberately shifted starts, under the same bit budget.
R25 CPU environment, no seeds. Run OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. costs.csv stores all four interventions. Analysis prints both orders at every horizon.
