## Persistence shift — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup including references 15.11 s, evaluation 29.95 s. R117 mass conservation and R131 cached .6 comparison passed.

|Repeat|Law|Single|Mixture|Equal|Center single / mixture|
|---|---|---|---|---|---|
|.3|Local|.031199|.031566|.026731|.714 / .709|
|.3|Global|.046538|.044798|.039259|.336 / .335|
|.6|Local|.027031|.027850|.035219|.850 / .848|
|.6|Global|.022720|.021167|.018734|.335 / .335|
|.9|Local|.150892|.155213|.159738|.648 / .643|
|.9|Global|.007177|.006719|.006487|.334 / .334|

Global .3 single minus mixture .001740 [.001466,.002015]. Equal beats both there. Self-audit. Same R157 models on fresh samples with common random numbers across persistence, no test fitting. True center and dynamic programming targets used only for audit. Improved global prediction coexists with chance identification. This within-family shift changes the estimand too. High local error at .9 could reflect changed observations or changed passage probabilities. Cross them next.
