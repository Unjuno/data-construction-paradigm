## R168 Peer interpolation
H. Using the other 63 worlds in a homogeneous batch beats midpoint by >.001 pooled MSE.
T. R167 models and settings, new split 168. Contiguous groups of 4,16,64,256 test worlds at fixed persistence. Average raw equality excluding self then interpolate and clip once. Negative control pairs each group half and half across strengths using independent draws (separate split 169 for .75 in mixed groups). Include own and informed.
D. Seed paired t 95% lower midpoint minus homogeneous at 64 above .001 PASS, upper below FAIL else UNCERTAIN.
C. Nonlinear drift in equality may persist after averaging. Mixed batches violate stationarity.
U. Transductive access to peers, no labels, no new probes per prediction, requires latency and shared environment.
