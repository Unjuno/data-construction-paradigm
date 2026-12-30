## R231 Reversal augmentation
H. Adding a reversed copy with flipped label to each diverse training world improves .85 accuracy by >.002 over finite training.
T. 64 new seeds 23100–23163, R229 staged maps, diverse counts and feature dimensions, 32 views. Compare original 8192 samples, reversal before coding (known exchange), wrong swap before coding with flipped labels, and twice as many independent worlds. Match first 8192 samples, directions and penalty per mean squared loss. Validate oracle reversal relation and exact test integration on all R229 strengths. Report source acquisition and compute costs.
D. Paired seed 95% t lower reversal minus original at .85 above .002 PASS, upper below FAIL else UNCERTAIN.
C. Averaging gradients with opposite labels can reduce variance or cancel useful statistics. Extra independent data may dominate. 
U. Known physical symmetry, raw 27-bin histograms required, same fixed search menu. No new physical exposures for augmentation, twice the encoded rows.
