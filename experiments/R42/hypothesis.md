## R42 realized terminal calibration
H. Learned shrinkage still beats coarse by .005 normalized terminal risk with one realized binary terminal outcome per calibration world.
T. 32 fresh seeds 4200–4231. Repeat R41 selection, 128 calibration sets of 64 worlds per seed at n=1024. Independent fresh aligned terminal paths conditional on each sampled latent world. Generate labels by sampling odd parity from binomial flip counts for IID and odd-pair counts for dependent. Compare one outcome, mean of 16 outcomes (first shared), exact expectation and R41 methods. Test risk against true probabilities, not realized outcomes. Record equivalent primitive cost and selection cost. Validate simulated frequencies with independent seed.
D. Primary coarse minus learned at one outcome, 95% paired t over seed means lower > .005 PASS, upper < .005 FAIL else UNCERTAIN.
C. Increased noise can favor a coarse readout. Multiple labels increase exposure and are diagnostic only. Test risk still uses known model for evaluation.
U. One fixed law and finite calibration sets. No extrapolation of scale or efficiency.
