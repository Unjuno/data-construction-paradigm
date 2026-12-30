## R211 World histogram signatures
H. Comparing nonlinear signatures of individual 64-view worlds recovers reversal more often than comparing averaged pair laws, by >.10.
T. 96 seeds 21100–21195. Same R210 source law, 4096 worlds per class. Select among all six permutations by min squared distance between mean random Fourier features of 27-category frequency histograms. Use 256 common Gaussian projection directions per seed, both sine and cosine, bandwidth .10 in histogram L2. Compare same-sample pair selector. Include identity control using independent draws from first class as second. Log selection and costs. No deployment search.
D. Paired seed 95% t lower nonlinear minus pair recovery above .10 PASS, upper below FAIL else UNCERTAIN. Report exact identity and reversal recovery intervals separately.
C. Bandwidth can hide variation and finite feature noise can swamp the difference. Reversal and identity remain near symmetric at these scales.
U. Fresh data, prechosen kernel. Candidate order fixes ties. Population TV and downstream accuracy are separate.
