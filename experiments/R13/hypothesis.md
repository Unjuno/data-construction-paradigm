## R13 stress test
H. Cubic features lose their advantage over linear under amplitude shift.
T. 24 independent seeds 1300–1323 fixed. R12 training unchanged. Test the same 512 scenes at mechanical multipliers 1, 2 and 4, leaving initial temperature unchanged. At 24 steps compute per-seed relative squared error sum(error²)/sum(truth²) capped at 1 for the primary score. Keep uncapped values and nonfinite element counts, score nonfinite runs as 1. Include uncorrected spring.
D. Primary cubic minus linear capped score at 4x. Paired 95% t interval lower > .01 PASS, upper < .01 FAIL, otherwise UNCERTAIN.
C. Extreme values may dominate the mean. Include median scene relative error and count of scenes with nonfinite outputs. Inspect ID separately.
U. Single scale family. Capping measures failure relative to zero prediction and hides severity. Nonfinite outputs indicate numerical failure, not a mathematical proof of divergence.
