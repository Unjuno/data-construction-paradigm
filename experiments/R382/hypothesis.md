## Does the safeguard survive a fitted readout?
H. With 512 independent readout examples, nested six retains lower mean withheld regret than free six.
T. 512 fresh paths seeds 382000–382511. Use R381 selection at 8192 labels. Freeze codes. Draw independent nested readout counts [382,seed,1] at 32,128,512,2048,8192. For each block choose a threshold-two action maximizing empirical gap-weighted expected success, using known conditional reward table. Uniform tie over all maximizing layouts. Empty block uses known global prior. Evaluate exact true regret relative to full-information oracle. Average source ties exactly as R381. Include five, free six, nested six and exact readout.
D. Paired 95% t interval at 512 on free minus nested above zero PASS, below FAIL else UNCERTAIN.
C. Estimation error and fragmented blocks can offset better representation. Readout sees labeled gap examples, not direct action rewards. Known reward table and source feasibility remain.
U. One selected finite world. Other sample budgets descriptive. No held-out label use before freezing.
