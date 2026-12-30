## Empirical optimal acquisition
H. Exact empirical optimization improves mixed L12 intermediate MAE over R304 pair-greedy by >.005.
T. 128 fresh seeds 306000–306127. Same R304 full panels, mixed arm. Optimize number of positive panels with two detected changes. Each training row has marked positions spanning at most four sites. DP scan retaining last three choices and number selected, resolve ties lexicographically. Verify DP against exhaustive search on first two seeds and assert no training loss vs pair. Evaluate +2/+4/+6 and 0/+8. Report timing and state count.
D. Seed t 95% interval pair minus DP intermediate MAE wholly above .005 PASS, below FAIL else UNCERTAIN.
C. Better empirical optimization may overfit. Uses a locality prior and full panels; score each row once using rightmost mark.
U. Same known decoder, dimension and layout as R304. No target selection.
