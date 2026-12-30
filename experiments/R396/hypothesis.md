## Reward estimation versus action quality
H. Adaptive lowers average squared error across action success probabilities vs fixed 75% averaging despite higher regret.
T. Replay all R395 cases. Compute per-block MSE vs true conditional 1820-action probabilities, weighted by population block frequency and averaged over policy ties, laws and seeds. Empty blocks predict zero. Compare adaptive and fixed, verify regrets exactly, report by law. Verify shrinkage against sample variance of expanded scans.
D. Paired fit 95% interval on fixed minus adaptive MSE above zero PASS, below FAIL, otherwise UNCERTAIN. R395 regret direction established separately.
C. Large improvements for suboptimal actions may dominate MSE. Population truth used for evaluation only.
U. Exploratory paired decomposition, same selected family. No training changes.
