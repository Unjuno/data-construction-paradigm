## R40 calibration-size crossover
H. At 64 examples one-bit independent readout has lower expected normalized terminal risk than full four-bit bin means; by 1024 examples full wins.
T. Condition on each frozen R38 independent and shared map and compare full. Integrate R38 random calibration exactly by binomial occupancy for sizes 1,4,16,32,64,128,256,512,1024,4096 on original and terminal. Predict using empirical bin means, global training mean if empty. Verify one-example risk and simulated calibration at 64 and 1024 with 512 independent replications each, seeds 4000–4001, for full and the most frequent independent mask. Record approximation residuals.
D. PASS if mean across R38 selections of full minus independent normalized terminal risk > .01 at 64 and < −.01 at 1024. FAIL otherwise. UNCERTAIN within 1e-9 or simulation differs by >5 Monte Carlo standard errors plus 1e-9.
C. Full observation can always be coarsened. Any disadvantage concerns the estimator and allocation of examples, not an information deficit.
U. Conditional expectation over calibration only. No inference beyond archived selections. Numerical finite sums and MC diagnostics.
