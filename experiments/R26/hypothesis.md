## R26 hidden observation phase
H. Extending the observation interval from two to four transitions improves four-bit prediction when phase is unknown and fixed per world.
T. R25 law, uniform independent phase (aligned or offset by one). Target always refers to an aligned trajectory. Independent reset observations share phase, no cross-reset carryover. At n=16,64,256,1024 use even block lengths 2,4,8,16,32,64 and 64n transitions per sensor. R25 four-bit counter and raw. Integrate each phase before combining likelihoods. Compare phase supplied, independently randomized per reset and always aligned. Check offset enumeration and two-step lower bound.
D. At 1024 hidden fixed phase four-bit MSE for length 2 minus length 4 > .002 PASS, below FAIL, UNCERTAIN within 1e-10 or column residual >1e-9.
C. Two-step offsets mimic IID exactly. Four steps may confound rate and law. Longer blocks reduce sample count. Retrospective best length descriptive.
U. Artificial phase prior, supplied likelihoods, no learned decoder. No random sampling error.
