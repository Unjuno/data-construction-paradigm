"""Check the rotation-orbit argument on sparse, periodic and tied panels."""
from run import canonical as minimum, np
from R339.run import canonical as peak

rng = np.random.default_rng(340)
x = rng.random((10,16,60))<.03
x[0] = False
x[1] = True
x[2] = np.eye(16,dtype=bool)[:,np.arange(60)%15]
x[3] = np.tile(x[3,:,:10],6)
for f,g in [(minimum,peak),(peak,minimum)]:
    assert np.array_equal(f(g(x)),f(x))
    assert np.array_equal(f(f(x)),f(x))
    for j in range(60):
        assert np.array_equal(f(np.roll(x,j,axis=2)),f(x))
