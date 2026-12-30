## Anchor likelihood from unlabeled records
H. Likelihood-based anchor estimation and schedule regeneration reduce R323 MAE by >.002.
T. 64 fresh seeds 325000–325063. R324 gaps and shifts, 16 panels. Hold R323 estimated gap. For every integer shift −8 to 16 compute exact probability of detected subsets under the known width mixture, location reliability and hit rate. Include silent panels and finite observation boundaries. If all likelihoods vanish revert to median. Under a uniform shift prior take posterior median shift. Compare original, reranking with fixed candidates, regenerating the sixth layout, and span. Verify likelihood table against full 8192-start summation and normalization. Track fallback counts, time and absolute shift error.
D. Paired seed 95% t interval original minus regenerated MAE wholly above .002 PASS, below FAIL else UNCERTAIN.
C. Known simulator supplies a strong prior. Wrong gap can make all hypotheses impossible. Shift grid is broader than actual deployment.
U. No labels used, same calibration and query budget. Correct width mixture assumed.
