## Staggered bin origins
H. Cycling the start of width-six bins across panels reduces MAE by >.001 relative to fixed origin zero and recovers over half the duplicate-to-fine loss.
T. Eight independent R352 fits seeds 355000–355007, target streams [355,seed,1]. Evaluate fine, duplicate zero, unit zero and staggered unit on matched draws. Stagger by panel index modulo six on the circular 60-column array. Undo offsets during expansion. Each pooled arm uses 160 bits, no per-panel metadata since the schedule is known. Log edge-bin participation.
D. Fit-level paired Bonferroni 97.5% t intervals for unit zero minus staggered and (duplicate + fine)/2 minus staggered. Both lower bounds above .001 and zero respectively PASS, either upper below threshold FAIL else UNCERTAIN.
C. Edge wrapping joins nonadjacent physical sites. The staggered measurements are not recoverable from the fixed pooled bits. Aggregate panel origins can improve coverage or introduce noise.
U. Frozen fine forest and clean queries. Coarse encodings are derived from matched full observations. No physical read savings.
