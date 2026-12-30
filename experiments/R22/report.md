## R22 randomized counter
PASS. Selecting at n=16 by latent-index mutual information chose r=.75, a=.2. At 1024 the capped counter MSE .00472602 fell to .00204326, difference .00268276. Best source-MI constant retention .375 reached .00210789. Entropy selection reached .00299811 despite higher entropy (3.922 vs 3.370 bits). Offline quantiles .00081976 retain an advantage with more internal storage. Max normalization error 2.06e-12. All constant cases agree with thinned binomials.

Self-audit. The transition law advances with probability p*r/(1+a*j) on each primitive trial. Matrix powers integrate over the counter randomness. This is a known-model design, not learned from unlabeled observations. The source index is privileged and the posterior decoder knows the new horizon. Most of the gain is available from constant thinning. Next hide the index and learn from paired samples only.

R19 environment. OPENBLAS_NUM_THREADS=1 python -W error run.py fresh.csv then python analyze.py fresh.csv. counters.csv repeats the single .00310 s grid search cost per row. This excludes evaluation, hardware and random number generation. Float64 integration only.
