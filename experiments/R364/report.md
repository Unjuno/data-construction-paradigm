## R364 — PASS (exploratory)
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Fine .087163, matched .077270, independent fixed .080452, varying .076916. Matched minus varying .000354 [−.000461,.001170], fine minus varying .010248 [.006990,.013505]. Varying met the .002 noninferiority margin, without establishing superiority over matched. Fixed masks shared 35.13 of 160 sampled positions on average. All matched scores reproduced.

Summed worker seconds 17.32 generation and verification, 29.87 training, 15.44 common and 92.70 search excluding target generation and scoring. Same 3932160 unique source readings, 320 calibration and 16 query target readings. The exact deployment mask was unnecessary under this criterion, but the rate law and budget were shared. Test transfer to contiguous blocks at the same cost on independent data.
