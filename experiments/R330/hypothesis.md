## Does local calibration inform layout choice?
H. Conditional ranking beats both a layout index drawn independently from the same fit's deployment frequencies and the best R329 threshold (two) by >.001 endpoint MAE each.
T. Independent R328 replication, 16 seeds 330000–330015, 252 cells per fit. Evaluate all five layouts on each cell. Integrate over all permutations of selected indices within fit for an exact marginal baseline. Keep cell-specific construction of each layout. Same source and target sizes, costs, and geometry grid.
D. For each control minus learned compute paired fit-level 97.5% two-sided t intervals (Bonferroni). PASS if both lower bounds exceed .001, FAIL if either upper bound below .001, otherwise UNCERTAIN.
C. A strong default layout could suffice. Frequency matching is a retrospective diagnostic using unlabeled calibration only. Inspect best fixed index in hindsight too.
U. Fixed grid, fresh random worlds. Conditioning benefits can reflect geometry or within-cell noise. No zero-shot decoder claim.
