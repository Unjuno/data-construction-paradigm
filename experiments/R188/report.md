## Identification vs prediction — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 17.96 s, scoring 2.37 s, reference 1.98 s. Three fits on common short paths, four reads per learned deployment, two required by fixed heads. Probe budget 96 transitions.

|True spacing|Routes 1 / 3 / 5|Learned|Equal|Ignore extra for route|Fixed 1|Fixed 3|Fixed 5|
|---|---|---|---|---|---|---|---|
|1|1024/0/0|.035514|.035511|.035514|.035514|.034900|.035613|
|3|23/903/98|.033831|.033850|.033810|.038144|.033918|.032129|
|5|0/242/782|.031813|.031865|.031759|.039520|.033882|.031138|

Fixed five minus learned −.000759 [−.001110,−.000408]. Equal minus learned .000023 [−.000014,.000060]. Informed minus learned −.000196. Uniform minus learned .001254.
Self-audit. Labels enter scoring only. All heads use the same two unknown views and scale/orientation. Verified sorted features against equality codes and selected risk against route logs. Informed matching also trails fixed five in aggregate. Correctly identifying a sensor does not guarantee selecting the lowest-risk predictor under simultaneous horizon and strength shift. Evaluate the opportunity cost of reference access.
