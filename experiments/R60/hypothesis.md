## R60 noise persistence shift
H. Changing from episode-level to report-level noise redraw reverses the R59 empirical advantage over an estimated mean-rate plug-in, despite identical marginal error.
T. 32 new seeds 6000–6031. Repeat R59 source training at L=4 and 32768 episodes. Lock models. Evaluate fixed eight probes at L=32 for episode-persistent and independently redrawn errors on the same R58 grid, marginal error .275. Use exact finite sums; check factorization by enumerating all sequences of up to four noise indices and directions. Record controls and each seed contrast. No deployment fitting.
D. Estimated plug-in minus learned under persistent noise AND learned minus estimated plug-in under redrawn noise. PASS if both paired 97.5% t lower bounds >5e-7, FAIL if either upper below, else UNCERTAIN.
C. The independent report process favors the single-rate model by construction. The target is a diagnostic reversal, not universal model ranking. Same source calibration paired across deployment laws.
U. Training seed uncertainty only. Known drift model and order labels supplied, two synthetic noise laws.
