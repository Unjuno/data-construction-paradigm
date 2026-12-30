## R400 — PASS
Cloud CPU NumPy SciPy scikit-learn. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At 5:3 raw .025665, fixed .028585, chosen .015678, forced half-turn .010887. Registered gains .009987 [.008207,.011768] and .012907 [.010760,.015055]. Selected half-turn 256/192/4/0/0 times out of 256 for j=4..8. At 6:2 chosen .023866 vs half-turn .009394. At 8:0 half-turn .070233 vs raw .019178. Symmetry detection and useful averaging can disagree.

256 frozen codes from 8192 labels each, five independent sets of 512 full scans. All mixture weights verified by direct rewards. Simulated distribution inputs excluded from selection. The shift rule compares indicator distributions, not the decision margin. Locate the population half-turn boundary.
