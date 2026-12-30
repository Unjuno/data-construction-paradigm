## Late clock deviations
H. Even with a bounded Lipschitz log amplitude, state-only clock choice may require exponentially many transitions for worst-case expected endpoint error .1.
T. R294 access, L even >=32. Define x=k/L, log2 amplitude ±max(0,2x−1), reset 2^(-k+amplitude). Compare two hypotheses and upper bound via observing at L. Derive uniform adaptive lower bound by clock, audit peak KL numerically at L=32,64,128,256,512,1024. Compare direct refresh flags and states. Verify small-size risk by CDF at best state clock. State whether order matches.
D. PASS if exponential lower bound proven and numerical checks agree, FAIL on counterexample else UNCERTAIN.
C. A controlled readout of the transition rate or clock derivative would be extra access and might remove the barrier.
U. Observation lower bound only. The pair has a change in slope and lies outside R295. No complexity claim for evaluating a supplied formula.
