## Shared schedule — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Joint enumeration .059 s. CSV law −1 marks the uniform mixture over drift and law. TV computed after averaging signed differences.

|Strength|Ordered mixture TV|Optimal accuracy|
|---|---|---|
|.45|.00258747|.50129373|
|.75|.00226293|.50113147|

Max conditional ordered TV .005180. Sorted, common permutation and independent schedule conditional TV all below 9e−17. Equal-prior accuracy is (1+TV)/2.
Self-audit. Same single-triple marginals verified. A shared schedule gives an average of products, so the R201 factorization no longer applies. Local transition satisfies detailed balance since off-diagonal stationary flow is proportional to a_i a_j. Reversing the tuple therefore swaps its gaps. Schedule B is exactly schedule A reversed. This holds also for the global mixture. Sorting each tuple or averaging over a shared uniform permutation absorbs simultaneous reversal for any number of blocks. The weak ordered difference concerns mechanism identification only. More replicates could recover the local schedule, but global trajectories have no clock evidence.
