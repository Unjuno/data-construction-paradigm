## Breadth vs views — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Interleaved timers include constructing one-hot maps and count states, exclude shared candidate draws and law construction. Target evaluation 5.26 s.

|Views|Candidates|Mean target accuracy|Search seconds|Count states per map|
|---|---|---|---|---|
|3|64|.511815|.881|20|
|3|128|.514226|1.646|20|
|8|64|.514394|1.541|165|
|8|128|.516531|2.977|165|

Eight-prefix minus three-full .000168 [−.001053,.001388]. Wall ratio .936 meets the time criterion. State evaluations differ by a factor of 4.125. No equivalence claim. Self-audit. Prefix candidate sets shared and selection independent of evaluation. Improved ranking alone is not enough to justify reduced breadth here. Test shortlisting then rescoring at equal state count.
