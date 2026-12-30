## R177 Frozen cutoff
H. Rejecting sharing at R176 score >.0005 improves MSE over lower-tail fallback by >.003 at .25 corruption while costing <.0005 vs adaptive on persistence groups.
T. Fresh 17700–17731. R175 samples and five noisy orderings plus persistence. R176 line from L12 calibration, cutoff chosen between R176 mean scores. On rejection use pooled. Include old fallback, adaptive and pooled. Check actual flip rates and midpoint invariance.
D. Paired empirical bootstrap 20000 draws RNG 177, 97.5% intervals. Both lower gain and upper cost clear margins PASS, either opposite bound misses FAIL else UNCERTAIN. Constant bootstrap describes observed draws only. Report exact 95% binomial rejection intervals.
C. Weaker sorting or different group sizes may evade detection. 
U. Fixed group size, threshold informed by R176 only. No shape or world shift guarantee.
