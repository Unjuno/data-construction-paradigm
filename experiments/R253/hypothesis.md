## Shared latent rate at fixed observation count
H. Two length-three trajectories with a common rate recover at least half the TV of a single length-five trajectory.
T. R252 laws, independent starts and transitions conditional on q. Enumerate all 729 pairs with common or independent rates. Verify marginals, normalization, compare full pair TV to equality of both endpoints in both paths (both return), and one length-five path plus independent singleton to match six observations and four transitions. Report Bayes accuracy and distant absolute risk for equal priors.
D. PASS if independent TV zero, shared TV positive and at least half single-path TV, FAIL otherwise. UNCERTAIN on arithmetic failure.
C. Sharing q changes acquisition, not postprocessing. Splitting paths may discard Markov state continuity.
U. Exact enumeration, no random seeds. One group per decision. Rate grouping is known.
