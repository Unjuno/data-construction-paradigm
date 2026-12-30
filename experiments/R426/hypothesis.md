## Finite value of a stale sensor
H. Independent uniform mode refresh with probability .10 after each query rules out profitable single-calibration reuse for any horizon, while .05 allows it by 20 queries.
T. First query shares calibration mode. R425 exact conditional risks. Derive geometric bound for any one fixed Walsh schedule with uniform temporal mask after calibration. Validate against four-state transition matrix iteration to 128 steps and simulate 4096 independent calibration seeds 4260000–4264095, averaging all initial modes. Compare one prespecified upgrade as R425. Include perfect alignment avoidance bound.
D. PASS if perfect avoidance total gain ceiling at .10 is below upgrade value and paired 95% t lower bound on cumulative net gain at .05 and M=20 positive. FAIL if perfect avoidance ceiling at .10 exceeds upgrade (perfect policy counterexample) or upper at .05 negative. Else UNCERTAIN.
C. Temporal correlation or re-calibration can change the result. Uniform redraw can retain the old mode.
U. Bound restricted to the four fixed schedule classes and supplied endpoints. Exclude policy updates from query data.
