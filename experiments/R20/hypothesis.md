## R20 matched transition budget
H. Keeping the count of all flips improves expected terminal probability estimation over retaining only interval endpoints at matched 64n transitions.
T. R19 law and uniform prior. Exact finite sum over every possible sufficient statistic using float64 binomial probabilities at n=16,64,256,1024. For each block length b in 1,n/4,n/2 observe 64n/b independent blocks starting at zero, count endpoints equal to one. b=1 is the total flip count. Compare posterior means of terminal occupation under squared error. Validate by independent Monte Carlo on 32 seeds 2000–2031 with 256 paired worlds per seed at n=1024, from shared block flip counts. No terminal labels for fitting.
D. Primary expected MSE at b=n/2 minus b=1 for n=1024. PASS above .00005, FAIL below, UNCERTAIN within 1e-10 of threshold or failed normalization. Monte Carlo paired 95% t interval as diagnostic only.
C. Prior and observation time known, different storage costs. Endpoints do not reveal even flips. Transition count is matched, not output bits.
U. Only eight possible rates, numerical summation and known model. Validate normalization to 1e-9. No inference to unknown laws.
