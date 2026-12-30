## Is a single spurious distance driving the learned advantage?
H. Requiring three panels with span >=8 rather than one removes at least half the R328 mean advantage.
T. Exploratory replay of all 4032 R328 deployment cells using fresh computation of features from the recorded seeds, verify span and selected layout scores to 1e-12 against stored data. Compare routing on at least 1,2,3,4 panels. Same candidate schedules and calibration costs. No refits. Evaluate excursions by gap.
D. Paired 95% t interval across 16 fits for (span minus robust3) minus half (span minus learned) wholly above zero PASS, below FAIL else UNCERTAIN.
C. Threshold count may trade false positives against rare true detections. Reused deployment cells mean an independent confirmation is required.
U. The robust rule still uses a supplied spatial scale. Comparisons address ranking only.
