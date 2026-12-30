## R46 within-window observation
H. A four-bit sensor tracking double flips as well as odd events beats uncompressed R45 endpoint counts by more than .02 normalized risk.
T. R45 law and exposures. Observe the state between the two transitions in each window. Accumulate across both phases two saturating counters (0..3), one for exactly one flip, one for two flips. Compare R45 raw and clipped endpoints, pooled odd count alone and pooled total number of flips clipped at 15. Compute likelihoods via finite-state matrix powers over mutually exclusive event categories conditional on latent world. Verify against direct short-sequence enumeration and R45. Report law information and normalized terminal Bayes risk.
D. R45 raw minus joint four-bit > .02 PASS, below FAIL, UNCERTAIN within 1e-9 or mass or verification discrepancy >1e-9.
C. Pooling drops phase identity. Intermediate state sampling adds read cost despite equal transition and message budget. The simulator permits noninvasive access. No sensor optimality claim.
U. Fixed law, analytic decoder, numerical sums. No sampling seeds.
