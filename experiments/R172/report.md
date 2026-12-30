## Grouping counterexample — PASS for harm
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Fits 9.66 s, data and ordering 1.37 s, evaluation .09 s, references 1.03 s.

|Order|Law purity|Fraction|Adaptive|Pooled|Half|
|---|---|---|---|---|---|
|Persistence|.549|.863|.023148|.026131|.023662|
|Random|.550|.052|.026135|.026129|.026289|
|Law|.998|.979|.053572|.026549|.037150|

Law adaptive minus pooled .027023 [.025694,.028352]. Midpoint .028464 invariant under permutation. 
Self-audit. Law labels construct ordering and purity only. The same worlds and latent targets are permuted. The human rule assigns high confidence to a different source of variation and amplifies error. Strong grouping alone does not justify sharing. Test a necessary variance condition for the endpoint interpolation model. Partial grouping could evade this check.
