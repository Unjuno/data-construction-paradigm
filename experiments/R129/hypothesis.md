## R129 missing persistence state
H. R128 affine still improves over frozen short labels by .001 at an unseen persistence rho=.3.
T. Recreate R128 fits from 32 identical seeds and 2048 paths per state. L=44,48, 64 probes. Keep actions and readout from the two-state menu {0,.6} fixed before evaluating at rho=.15,.3,.45. Independent target persistence fixed per panel cell, same uniform k and supplied orientation. Score using true likelihood for evaluation only. Include optimum predictor given persistence for the same masks, prediction bias and endpoint replay against R128. Independently verify passage calculations at .3. No target refit.
D. Mean frozen minus affine MSE across sizes at .3, paired 95% t lower >.001 PASS, upper below FAIL else UNCERTAIN. Other values descriptive.
C. Misclassifying an intermediate law as an endpoint can induce discontinuous predictions. Biased short labels may help. The R128 seed reuse pairs models and does not validate new training samples.
U. New persistence strengths, same generating family. Known orientation and exact likelihoods for endpoint laws only in the learner.
