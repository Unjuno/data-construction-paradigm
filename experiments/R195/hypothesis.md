## R195 Population sign boundary
H. Original minus swap-averaged MSE decreases strictly across d=1..5 at each of .3,.45,.6,.75,.9, changing sign exactly once per strength.
T. Frozen R194 population weights. L32 five spacings by five strengths. Report by latent law and pooled. Verify agreement on shared cells with R194. Use exact categorical expectations of unbounded quadratic loss when scores in [0,1] verified by additive extrema, otherwise enumerate clipped tuple losses.
D. Deterministic PASS if every row has adjacent decreases >1e-7 and endpoints straddle zero by >1e-7 with no near-zero cells. FAIL for any reversed inequality beyond tolerance, else UNCERTAIN.
C. Global law is spacing invariant. Strength changes the target too and may move the crossing outside the available block.
U. Fixed observer, synthetic grid and regularization. No extrapolation past last spacing.
