## Amplitude alias at the selected clock
H. At fixed 65536 transitions, splitting equally between clocks 4 and 7 reduces L32 absolute risk by >.08 relative to clock 7 alone.
T. Cross independent exponent sign d and amplitude sign a in {-1,+1} uniformly, refresh at clock k equals 2^(-k+(3a−d(k−4))/16). Confirm exact alias for a=d at 7 and pairwise identifiability at 4+7. Compute posterior median predictions by binomial likelihoods. 64 seeds 30000–30063, 256 count replicates per world and design. Compare 7, 4, equal 4+7, 6 and 8. Compute analytic single-clock alias lower bound and test Monte Carlo consistency. Report MAE and sample simulation time.
D. Paired seed t 95% interval for 7 minus split risk wholly above .08 PASS, below FAIL else UNCERTAIN.
C. Clock 6 or 8 may separate all hypotheses without splitting. Known four-point prior may overstate generalization.
U. Known model family. All clocks before target, no target labels for inference except analytically specified candidate values.
