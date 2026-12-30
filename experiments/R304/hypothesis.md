## Learning across coordinate conventions
H. Training on 0 and +8 shifts lowers mean L12 MAE over unseen +2,+4,+6 by >.01 versus shift 0 alone.
T. 128 seeds 304000–304127. R301 full panels, equal 2048 wide examples per arm. Restrict candidates to −12 through 11 for both to permit shifting within recorded panels. Pair initialization then greedy, eight distinct positions. Shift second half by +8 only for mixed training. Evaluate both on −4,0,2,4,6,8,12. Same counts, decoder, training panels and search budgets. Report tail shifts and source performance separately.
D. Paired seed 95% t interval single minus mixed on mean of 2,4,6 wholly above .01 PASS, below FAIL else UNCERTAIN.
C. Mixing may partition the budget into disjoint clusters leaving poor coverage in the middle. Fixed position response, no deployment adaptation.
U. Two training conventions supplied. Exact target integration, no evidence of arbitrary coordinate recovery.
