## R127 predicting without long labels
PASS. Frozen minus affine total MSE .00293084, positive in all 16 cells. Average total .0229144 vs .01998355. Shared allocation optimum .01988560. Allocation regret .00048777 vs .000000115 and squared posterior bias .00254103 vs .00009783. State table error .00299951 vs .00011741.

Self-audit. Forecast tables and actions locked before generating long outcomes. For each retained count vector the conditional mean minimizes squared loss. Integrating the squared difference of the two predictions gives the additional readout error. Direct weighted loss and R126 action replay agreed. The 108 short probabilities use an exact recurrence. Law family, prior, orientation and parameter correspondence remain supplied. The inverse size coordinate is designed. Next remove exact short probabilities as well.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. forecast.csv short tables .028 s, search 1.170 s frozen and 1.142 s affine, audit 5.754 s. 4 transitions per probe, 64 or 256 retained bits. No wall-clock comparison to a direct solver.
