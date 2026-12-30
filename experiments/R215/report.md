## Source strength diversity — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Discovery 6.47 s including controls, classifier sampling 1.62 s, fits 9.97 / 9.58 s single / diverse across both representations, test sampling .56 s, prediction 5.00 s.

|Test strength|Automatic single / diverse|Equality single / diverse|
|---|---|---|
|.45|.58682 / .58698|.59305 / .62457|
|.60|.62103 / .60983|.70914 / .70123|
|.75|.56610 / .56021|.58005 / .58267|

Primary shifted gain −.00287 [−.00855,.00281]. Matched-strength change −.01120 [−.01912,−.00328]. Equality shifted gain .01707 [.01368,.02047] exploratory.
Self-audit. Discovery frozen at .6. Training sample count and directions matched, test strengths absent from fitting. Representation-dependent response motivates crossing discovery diversity with classifier diversity. These results do not establish that a broader source is generally harmful.
