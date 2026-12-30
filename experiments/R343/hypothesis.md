## Does duplicate expansion mediate the apparent benefit of losing resolution?
H. Empty-cut classifier accuracy improves by >.005 on duplicate-expanded OR relative to fine, and by >.005 relative to equal-probability left or right single-site expansion.
T. Independent 16 fits with R341 source seeds 343100–343115, train empty only. Fresh target streams [343,343000+i,1] with R341 geometry and both orientations. Compare fine, duplicate, left and right after OR pooling. Average left/right accuracy as a randomized side baseline. Compare full predictions, tie handling and per-gap effects. No ranker or endpoint inference for this diagnostic.
D. Bonferroni 97.5% paired t intervals on both gains across fits. Both lower bounds >.005 PASS, either upper below FAIL else UNCERTAIN.
C. Left and right differ by a global shift, so exact canonicalization predicts identical choices. Duplicate expansion preserves the same pooled information while reweighting columns. Fine observations can deterministically generate all arms.
U. This tests a frozen finite classifier and supervised orientation only. Check identical left/right predictions. A gain does not imply information creation.
