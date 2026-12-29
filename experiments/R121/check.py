from run import *
from R119.run import score
x = data(121,2)
np.testing.assert_allclose(scores(x),score(*x.T)*256/255,atol=1e-14,rtol=0)
for v in VIEWS:
    x = data(121,v)
    for j in (0,29,80,237,254):
        c = np.cov(MASKS[j][x].T)
        assert abs((c.sum()-c.trace())/(v*(v-1))-scores(x)[j])<1e-13
