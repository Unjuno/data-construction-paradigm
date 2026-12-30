## Source-only readout — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Shared classifier sampling 1.70 s, test sampling .87 s, inference 10.73 s including shuffled heads. Search and fits per arm below.

|Selection|.35|.85|Pooled|Shuffled|Search s|Fit s|
|---|---|---|---|---|---|---|
|Staged|.50592|.50441|.50517|.50016|2.27|10.57|
|Direct 8|.50384|.50326|.50355|.49911|.92|10.02|
|Direct 3|.50684|.50374|.50529|.49978|3.82|9.48|

Staged minus direct eight .001617 [−.000719,.003954]. Staged minus direct three −.000122 [−.002278,.002034]. Same winner on 19 and 21 menus respectively, identical predictions checked through scores.
Self-audit. R225 indices verified before testing, independent labeled training at 32 views with 8192 worlds per menu. Only source law enters selection, only source examples enter readout fitting. Target strengths are unavailable to predictors. Small absolute accuracy and uncertain gain warrant distinguishing source decision mismatch from finite fitting limitations.
