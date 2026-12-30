## R316 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Negative external / positive external / interior MAE: original .14380/.15028/.06717, odd-all .15446/.15211/.05720, fixed .14988/.15451/.05939. External increase .006248 (paired 95% CI .005347 to .007150). Selection 12.015 s including duplicate validation regeneration. Same operational panels as R315. Interior and expanded-window checks passed.
Validation gains for interpolation reversed externally, especially at negative shifts. Candidate and event support asymmetry offers an alternative explanation. No evidence for universal source ranking. Next calibrate coordinate translation using separate unlabelled local panels, counting their cost.
