## R387 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Calibration threshold 144. Raw minus chosen .001322 [.001085,.001560] averaged over five laws and .007964 [.007165,.008764] at uniform. Averaging selected 88.67%, 23.83%, 0%, 0%, 0%. At h=1 selected .024646 vs raw .023293. Equal weights matter.

256 independent paths, 8192 source labels and five times 512 full scans per path. Added 524288 simulated null scans shared across paths, nominally 16777216 binary readings, for threshold calibration. Intervals condition on this one threshold. The selector uses only observed maximum counts after null simulation. All layout incidences and uniform site probabilities checked. Test a marginally uniform joint shift next.
