## Cost of query supervision
H. With 16 wide queries per source cell, utility is within .0002 MAE of 64 and beats direction.
T. Replay all R347 fits. Train for 4, 16 and 64 queries using nested prefixes of the same detection arrays. Require exact agreement of full-budget predictions within 1e-12. Reuse direction predictions and verify side risks. Report equivalent readings, MAE, agreement and time.
D. Paired fit 97.5% t intervals for MAE64 minus MAE16 and direction minus MAE16. Both lower limits above −.0002 and 0 respectively PASS, either upper below its threshold FAIL else UNCERTAIN.
C. Query labels noisy at low budgets. The simulation still generates all 64 for pairing, so prefix costs are counterfactual, not measured wall-time savings.
U. Reused evaluation cells, same human-designed decoder. This compares incremental label costs only.
