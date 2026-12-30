## R20 matched exposure
PASS. Expected squared error rose from .00077620 to .00122782 when retaining half-horizon endpoint counts instead of flip counts at n=1024. Difference .00045162. Maximum probability normalization residual 1.25e-10. Independent paired simulation .00046 [.00042,.00049]. Quarter-horizon risk .00096736. No sampling interval is required for the full finite sum, subject to numerical accuracy.

Each block ends in state one precisely for an odd flip count. Its probability is (1−(1−2p)^b)/2. Thus the count likelihood is binomial and the uniform-prior posterior mean minimizes squared loss. The full statistic retains all rate information for this model. Conditional on total flips, placements are uniform independent of the rate. Endpoint counts can be sampled from that conditional distribution, so observing the full count cannot have higher optimal expected loss.

Self-audit. This isolates temporal grouping at fixed primitive exposure. Correct prior and dynamics supplied. No terminal training, candidate selection or fitted statistics. Simulation shares quarter-block flips and reconstructs both statistics before scoring. Aggregated counts have different worst-case encoding lengths (17 vs 8 bits at n=1024). Next equalize transmitted bits. No learned law or speedup claim.

R19 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Archived risks.csv uses seed 0 for probability sums, others for simulation. MSE differs from R19 absolute error and uses a different estimator.
