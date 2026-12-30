## R278 — PASS (exploratory)
Cloud CPU Python fractions. python run.py fresh.csv then python analyze.py fresh.csv. Sweep 2.946 s.
23/45 cells strictly beat fixed and 23/45 beat adaptive whole groups. Maximum TV gain 4594941/4294967296 at .25 and budget 11 for both comparisons, equivalent to .05349 accuracy points. All budget-12 values reproduced. The maximizing condition starts with a full triple, matching a fixed benchmark of 5+6 readings in total allowance, and uses about 9.24 readings on average.
Known likelihoods and exact evaluation preclude sampling error. Selection of a favorable grid cell does not demonstrate robustness. Test whether one decision after the first triple accounts for this advantage and whether a frozen policy transfers across neighboring rates.
