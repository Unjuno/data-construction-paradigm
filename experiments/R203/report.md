## Repeated views — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Tables .041 s, multinomial draws .877 s, all likelihoods 2.254 s. Likelihood scores 108 latent configurations per count vector. Direct categorical simulation avoids generating underlying paths and these timings do not measure acquisition. Each 256-view world would use 6144 transitions if keeping R200 full blocks.

|Strength|Posterior accuracy 2 / 16 / 64 / 256|Realized at 256|Local / global at 256|
|---|---|---|---|
|.45|.5013 / .5249 / .6000 / .6986|.7001|.9012 / .5015|
|.75|.5011 / .5300 / .6204 / .7262|.7254|.9491 / .4980|

Primary intervals [.69542,.70186] and [.72275,.72955]. Two-view residuals −.0000143 and .0000041 vs R202. 
Self-audit. The observer knows the family and prior, observes only counts, and never sees the schedule. Conditional on the global law, the gap pair is absent from the observation distribution. Thus global accuracy is .5 in expectation. Under local dynamics the first marginal identifies stationary distribution a. Each adjacent equality probability is sum(a²)+(1−sum(a²))rho^g for its gap g. These limits distinguish all six ordered pairs for 0<rho<1, and the two equality probabilities differ, unlike the global law. Empirical frequencies converge to those limits. Thus the equal-mixture accuracy ceiling .75 is attainable asymptotically. This does not imply high accuracy for limited samples. Test whether the two equality bits suffice at 256 views.
