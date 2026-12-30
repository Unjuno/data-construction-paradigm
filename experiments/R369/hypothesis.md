## Minimal code before the threshold is known
H. One binary symbol chosen from the full panel pair suffices to attain full Bayes value simultaneously for all four R368 tasks.
T. Compute all exact posterior ratios from R367 full counts. Enumerate contiguous partitions of ordered posterior values into 1,...,K cells, score optimal actions for every cell and threshold over 1820 layouts. Report minimum symbols, class MAP code (tie gap 4), and full posterior alphabet. A cell is lossless iff its members have a common maximizing action for every task. The set of posterior values admitting a specified optimal action tuple is an interval by linearity. Thus any lossless code admits a contiguous replacement with no more symbols by greedy interval covering.
D. Minimum ≤2 PASS else FAIL. Verify no compression beats full and singleton partition reproduces R368.
C. Different likelihood thresholds may require more than the most probable class. Ties can allow several valid partitions.
U. Known laws and finite action sets. Decoder sees task after encoding. No claim about unseen objectives or learned recovery.
