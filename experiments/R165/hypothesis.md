## R165 Unseen intermediate persistence
H. At .45 and .75, nearest-source schedule transfer beats common selection by >.0005 pooled MSE.
T. Seeds 16500–16531, train R164 at .3 and .9 only. Nearest selects the corresponding endpoint validation winner. Common minimizes unweighted mean endpoint validation. Both use the same two endpoint models for their selected schedule, interpolating clipped probabilities with known persistence weights. Evaluate 4096 L32 worlds per seed and test persistence. Controls include opposite endpoint selection, fixed 4x5 and widest. Check hit simulator at held-out persistence.
D. Seed paired 95% t lower common minus nearest >.0005 PASS, upper below FAIL else UNCERTAIN.
C. Optimal spacing may change discontinuously. Endpoint model mismatch may reverse gains.
U. Known parameter supplied, novel strengths within familiar family. Same schedule observation for two heads, predictions cost two model calls.
