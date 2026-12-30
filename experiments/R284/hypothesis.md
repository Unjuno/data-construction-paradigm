## Paired label-free mask inference
H. Inferring joint mask retention improves signed separation by >.0005 over marginal-only calibration on shared target noise at .40.
T. 128 independent seeds 29328–29455. Train R280 count-table policy on 65536 clean groups per law for a noise-free source. Freeze route. For target rates .40/.65 and shared or independent masks draw 512 unlabeled groups. Estimate marginal retention from mean adjacent agreement centered at random level .5 per path. Estimate joint retention from product of centered path counts divided by source expectation. Project to feasible joint interval. Transport source tables by probabilities of neither, one, or both retained. Compare marginal-only estimate, frozen and true mask transport. Exact target scoring.
D. Paired seed t 95% interval joint minus marginal-only at .40 shared wholly above .0005 PASS, below FAIL else UNCERTAIN.
C. Paired statistics can raise variance under independence. Source paths share physical rates, so normalize by empirical source product.
U. Known redraw mechanism and common marginal noise. Extra 3072 readings per calibration, independent population queries.
