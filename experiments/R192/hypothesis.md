## R192 Fixed-model role ablation
H. Averaging original and swapped logits before clipping lowers true-partition MSE by >.001.
T. New 19200–19231. Fit only R191 true model. Score original, swapped, preclip mean and clipped-output mean. Verify preclip mean equals scoring a duplicated pooled input with these same coefficients. Report unbounded MSE difference split into antisymmetric prediction energy and cross term with symmetric residual. Compare clocks 1,3,5.
D. Seed paired 95% t lower original minus preclip mean above .001 PASS, upper below FAIL else UNCERTAIN.
C. Refitting pooled model may still be needed. Projection removes role terms but cannot correct shifted intercepts. 
U. No new observations. Two forward passes for explicit averages, one for equivalent pooled input. No general claim of exchangeability.
