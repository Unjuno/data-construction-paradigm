## R186 Learned extra-read weight
H. Unlabelled variance minimization improves spacing-three accuracy over equal averaging by >.02.
T. Seeds 18600–18631. Per seed 32 disjoint balanced batches of 256 L32 worlds as R185, spacings 1,3,5. Four reads X paired with A,B and extra Y. For each reference R separately fit clipped w minimizing empirical variance of X−R+w(Y−X) on that batch. Default zero on zero denominator. Predict 3 if corrected contrasts have opposite signs or tie, otherwise 1 if both positive else 5. Compare ignoring Y, equal weighting, and weights from preceding cyclic batch. Report weights and overall accuracy.
D. Seed 95% paired t lower learned minus equal at 3 >.02 PASS, upper below FAIL else UNCERTAIN.
C. In-sample variance optimization may bias decisions, ignoring Y may work as well.
U. No labels for weight selection. Same read cost as equal. Previous batch requires stable deployment.
