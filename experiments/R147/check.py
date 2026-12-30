from run import *
from R143.run import lock
assert len(set(GROUP))==10
assert (GROUP[PERM]==GROUP).all()
rows = list(learn(147))
ref = list(lock(147))[1]
np.testing.assert_array_equal(rows[0][2],ref[4][:2])
for x,y in zip(rows[0][3],ref[5]):
    np.testing.assert_allclose(x,y,atol=1e-11)
assert (rows[1][2][:,PERM]==rows[1][2][:,None,:]).all()
