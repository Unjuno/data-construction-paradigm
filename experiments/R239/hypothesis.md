## Strength-conditioned transfer
H. Known-strength interpolation improves both shifts over the better of the two unconditioned baselines by >.01 each.
T. R238 with new 23900–23963 menus. Piecewise linear interpolation of source argmax cuts at .3/.6/.9, nearest integer ties up. Reverse metadata as control. Lock all before test. Compare against both .6-only and mixture on each shift.
D. Four paired t intervals with Bonferroni family 95%. All lower bounds >.01 PASS, any upper below .01 FAIL else UNCERTAIN.
C. Supplied strength helps calibration, but nearest cut may be unstable. Wrong metadata could reverse gains.
U. Known strength costs side information, unavailable in blind transfer. Fixed unseen law parameters within one family.
