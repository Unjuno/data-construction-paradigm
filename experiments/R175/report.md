## Partial sorting — PASS for harm
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Fits 11.75 s, data 1.64 s, evaluation .24 s, references 1.42 s. Invalid initial run retained as invalid_run.py and invalid_partial.csv (additional 7.97 s fits, 1.05 s data, .15 s evaluation, 1.07 s reference). Reused variable overwrote uniforms after first condition. Purity .981 at nominal .5 exposed the fault. Isolated flip uniforms and checked realized flip rates within .04 of design. Same seeds and decision.

|Flip|Purity|Sharing|Rejected|Screened MSE|Pooled|
|---|---|---|---|---|---|
|0|.998|.979|32|.026444|.026444|
|.1|.898|.960|0|.046104|.026211|
|.25|.749|.881|0|.033867|.026169|
|.4|.601|.512|0|.026879|.026167|
|.5|.550|.044|0|.026173|.026167|

Primary excess .007698 [.007259,.008138]. Previous variance check never fired. Self-audit. Same examples, unchanged midpoint. Tags only influence ordering. As little as 10% tag corruption hides harmful grouping from the lower-tail check. Threshold success at extreme purity gave no guarantee for nearby conditions. Test a second within-world statistic of the same observations.
