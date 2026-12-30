## R127 remove the long hit table
H. A per-state affine fit in 1/L on exact L=4,6,8 probabilities reduces total target MSE by .001 over freezing L=8 probabilities.
T. Same R126 panel. Short labels via R125 recurrences only. Fit per k, order, persistence. Clip extrapolated probabilities. Use the same forecast table for action choice and posterior readout. Lock all choices before long audit. Decompose total MSE into oracle best allocation risk, allocation regret and posterior prediction bias squared. Compare frozen vs affine. Verify decomposition by direct weighted loss and R126 replay. Include table MSE, time costs and source reference counts.
D. Equal-cell mean frozen minus affine total MSE >.001 PASS, below FAIL, within 1e−10 or failed checks UNCERTAIN.
C. Rare source sizes may be far from linear. Posterior averaging can conceal severe state error. Supplied grid and likelihoods remain privileged.
U. Known law menu and analytic short labels, no universal long extrapolation or speed guarantee.
