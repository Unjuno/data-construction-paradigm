from run import *
from R122.run import states
rng = np.random.default_rng(128)
for L in (4,8):
    y = states(L)[1][:,:2]
    hit = simulate(rng,L,16384).mean(-1)
    assert (abs(hit-y)<5*np.sqrt(y*(1-y)/16384)+.0001).all()
