"""Validate the scoring and routing invariants without reading experiment outcomes."""
import numpy as np
from run import simulate, features, count_long, GAPS, SHIFTS, score
from R312.run import N, GAP

rng = np.random.default_rng(917)
blank = np.zeros((16,60), bool)
assert count_long(blank) == 0
blank[:3, [1,9]] = True
blank[3, [1,8]] = True
assert count_long(blank) == 3
for g, d in zip(GAPS, SHIFTS):
    obs = simulate(rng, N, g, d)
    z, x, hits = features(obs)
    assert np.isfinite(x).all()
    for row in z:
        sites = (0,1,g,g+1)
        k = np.isin((row+d-np.arange(N)[:,None])%N, sites).sum(1)
        miss = (1+15*k)/16.**k
        ref = GAP/2*(.8*miss[:8].mean()+.2*miss[8:].mean())
        assert abs(score(row,sites,d)-ref)<1e-12
