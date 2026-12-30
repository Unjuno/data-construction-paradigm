## R457 — PASS
Cloud CPU Python NumPy SciPy mpmath. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 3.29 s with imports, calibration .235 s.

Source uniform weights .25 cycling, .20 Hadamard and .10 short full. Tuned diffuse endpoint TVs .054717, .053931, .032088. Cycling minus Hadamard .000786 [.000358,.001214], smaller than the untuned descriptive gap .006724. On sparse shifted laws raw TVs .083099, .079342, .046113 worsened to .187865, .183405, .090354. Packed full TV .016829 diffuse and .023215 sparse. Active TV for all arms is printed by analyze.py.

Calibration used 1024 law pairs with true jump probabilities and 21 scores per sensor. No target data chose weights. The 160-bit packet round-tripped 16 counters from 640 full observations. It trades local sensor access and memory for lower communication. Other interfaces follow R456. Source tuning affects both comparison magnitude and transfer failure. Test adaptive correction from empirical concentration without labeled sparse examples.
