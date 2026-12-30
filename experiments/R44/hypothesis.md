## R44 physical exposure frontier
H. At the same total calibration ceiling, reducing counter acquisition duration by 64x lowers the label repeat count minimizing expected full-bin readout risk.
T. R43 n=1024, e=.1 and budget 5242752. Two shifted batch lengths m=floor(32768/(2d)), l=floor(32768/(3d)), d=1,2,4,8,16,32,64. Cost 2m+3l. Preserve R30 two-bit counter rules and deployment exposure identical to training. Full-bin empirical means only, no selection. Enumerate r=1..128; use R43 analytic expectation and report intrinsic, finite noiseless estimation and outcome noise. Check d=1 against R43 and MC at r=1,16 under d=64 (seeds 4400–4401, 1024 replications).
D. PASS if best r at d=64 is strictly lower than d=1, FAIL otherwise. UNCERTAIN for ties within 1e-9, mass residual >1e-9 or simulation disagreement >5 standard errors. Other frontiers descriptive.
C. Lower exposure changes information as well as costs and may raise deployment risk. Optimum over grid with floors only. No evidence for universal resource allocation.
U. Known model for evaluation and design. No learned encoder or empirical search cost advantage.
