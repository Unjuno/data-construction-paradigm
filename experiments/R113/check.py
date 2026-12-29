from run import np,match,groups
rng = np.random.default_rng(113)
x = rng.integers(0,3,size=(64,64))
p = rng.permutation(128)
edges = match(np.tile(x,2)[:,p])
assert np.all(abs(p[edges[:,0]]-p[edges[:,1]])==64)
assert len(np.unique(edges))==128
m = groups(edges)[np.argsort(p)]
np.testing.assert_array_equal(m[:64],m[64:])
