## R34 binary code discovery
H. A one-bit partition maximizing mutual information between two independent observations of the same hidden world outperforms the joint-presence flag at 10% redraw.
T. R32 n=1024 b=2, redraw 0, .1, .5, 1. For each condition use the population joint distribution of paired 16-state observations sharing k, law and phase, independent given those. Search all 32767 nonconstant binary partitions modulo complement, assigning state 0 to bit zero. Lock the first maximum paired MI before evaluating matched posterior risk. Compare hand flag, uniform mean over partitions and a target-aware oracle minimum. Log winning masks, membership, MI, risks and search time. Verify against direct joint calculations and R32 flag replay.
D. At .1 flag minus selected risk > .0001 PASS, below FAIL, UNCERTAIN within 1e-10 or failed checks.
C. Shared phase may be a nuisance. MI rewards predictability without target relevance. Population pairs eliminate estimation error but require known source distribution. Oracle is an evaluation bound only.
U. Exhaustive search only over compressions of existing four-bit observations. Not a one-bit streaming sensor. Numerical sums only.
