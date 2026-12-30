## R218 Population vs finite discovery
H. Relative to single discovery, the diverse-source accuracy penalty shrinks by >.01 when replacing empirical projected pair differences with exact population differences.
T. Fresh seeds 21800–21831. R216 diverse classifier and test. Cross single vs diverse discovery with empirical vs exact R205 TV objective, all with reversal projection. Exact source mixes weighted by actual R216 class counts. Same initialization and training data across cells. Record population TV, Frobenius error, learned codes, costs and shifted accuracies. Verify exact contrast antisymmetry.
D. Paired seed t 95% lower on (diverse minus single at population) minus (diverse minus single empirical), averaged over .45,.75, above .01 PASS, upper below FAIL else UNCERTAIN.
C. Even population TV may favor codes unsuitable for transfer. Search local optima vary with objective and seed.
U. Mechanism diagnostic only. True source probabilities and exchange identity supplied to oracle arms. No deployment likelihood.
