## R239 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At .35/.85 interpolation scored .65724/.77012, single .63289/.62914, mixture .60956/.67893, reversed metadata .55012/.54000. Simultaneous 95% lower gains vs single .01663/.13119 and vs mixture .03670/.07612 all exceeded .01. Training 7.83 s, audit .84 s.
Knowing strength and reversal action enables calibration across unseen sensor maps. The interpolator uses source cuts only. Strength is independent of the balanced law label but conveys the appropriate decision regime. Wrong metadata sharply reduces accuracy. This is conditional transfer. Next replace strength with unlabeled calibration observations and count their cost.
