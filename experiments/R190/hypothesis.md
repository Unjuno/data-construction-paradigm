## R190 Integrated reference prediction
H. Directly pooling two unknown and two reference histograms improves MSE by >.0005 over using them for R188 routing.
T. New 19000–19031, R189 data. Train single fixed-five ridge with unknown blocks 0,1 and reference spacings 2,4 at block 0. Pool all four equally to preserve dimension. Compare R188 learned, fixed-five with four unknown and with two unknown. Also pool references from blocks 2,3 instead with matched training. Check same targets and histograms. All policies see 96 generated transitions and at most four triple reads.
D. Paired seed 95% t lower learned minus shared integrated >.0005 PASS, upper below FAIL else UNCERTAIN.
C. Redundancy within one block and loss of channel identity may hurt. Disjoint integration reduces overlap but changes independence. Source design counts differ for learned.
U. Synthetic supported clocks and unseen strengths. No new law claim.
