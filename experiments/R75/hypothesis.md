## R75 equal candidate count with abstention
H. A 33-option mixed family transfers better than 33 fixed options when both include zero probes.
T. R74 ratios, L=8 source and new L=18 target. Fixed 0..32. Mixed includes fixed 0,1,2,4,8,16,24,32 and all positive integer lead thresholds through first checkpoint for (early,late)=(1,4),(2,8),(2,16),(4,16),(8,24),(8,32). First tie in stated order. Lock choices before target. Evaluate only selected policies plus zero. Compare sparse fixed-only subset descriptively. Validate against R74 static source and R73 source gate outputs. Log setup, integration, transitions, reads and chosen policies. Use exact risks, no sampling.
D. Equal-weight mean fixed minus mixed target MSE >1e-6 PASS, below FAIL, UNCERTAIN within 1e-10 or checks fail at 1e-9.
C. This family was designed after R74. Matching count does not match time, flexibility or oracle supervision. Gains could reflect sparse static regularization.
U. Known priors and dynamics. L=18 is new and beyond the source but within previously explored size range. No independent law transfer.
