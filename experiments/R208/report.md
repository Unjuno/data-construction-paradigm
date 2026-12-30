## Repeat confirmation — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Candidate scores per method 124260 and 120090. Generation and checks 1.65 / 3.19 s using different samplers. Greedy .67 / .67 s, random .71 / .80 s. Evaluation 10.65 s.

|Views|Posterior greedy / random|Realized greedy|Greedy apparent / true TV|
|---|---|---|---|
|2|.57908 / .56659|.57796|.01140 / .000686|
|64|.60999 / .57847|.60967|.00922 / .001263|

Gain .03092 [.01899,.04285]. Direction reproduced, lower bound below .02. No change of margin. Initial .56400. Self-audit. New seeds and common test worlds. Two-view joint multinomial equals aggregating independent ordered pairs, and symmetrization gives exactly the R207 statistic. Expected difference verified. Views and independent source labels trade off. Most apparent separation is still spurious. A known reversal relation may reduce noise but adds human prior knowledge.
