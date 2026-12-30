from run import *
a,b = [covariance(data(135,L)[0]) for L in (4,8)]
q = exclude(a-b)
np.testing.assert_allclose(q@q,q,atol=1e-13)
assert abs(np.trace(q)-26)<1e-12
idx = np.random.default_rng(135).permutation(27)
perm = np.ix_(idx,idx)
np.testing.assert_allclose(projected(a,b)[perm],projected(a[perm],b[perm]),atol=1e-13)
