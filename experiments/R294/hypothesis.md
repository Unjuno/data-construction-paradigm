## Are quadratic readings necessary?
H. For R293, even adaptive state-transition measurements at clocks 4 through L need Omega(L²) steps for worst-case expected endpoint error <=.1 as L grows.
T. Restrict to a=0,b=±1. Bound conditional KL per transition uniformly over integer clocks, use chain rule and total variation to bound estimation risk. Audit worst one-step KL in both directions across clocks at L=16,32,64,128,256,512,1024 using high precision. Verify gap and bound constants. Compare fixed-clock likelihood error via binomial tails at linear and quadratic budgets.
D. PASS if uniform proof covering adaptive choices and nonvanishing numerical checks succeeds. FAIL on counterexample, otherwise UNCERTAIN.
C. Clock growth amplifies differences but suppresses event counts. Conditional sampling of rare events could evade the access model.
U. Fresh independent randomness per transition. No hidden-rate metadata, shared random numbers, jumps for free, or other measurements. This concerns statistical observations only.
