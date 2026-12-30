from run import np,signature,PERM,distances,pairs
rng = np.random.default_rng(21199)
x = rng.multinomial(64,np.ones(27)/27,size=128).astype(float)
w = rng.normal(size=(27,256))/.1
f = signature(x,w)
for p in PERM:
    y = x[:,p]
    np.testing.assert_allclose(signature(y,w),signature(x,w[np.argsort(p)]),atol=1e-12)
    np.testing.assert_allclose(pairs(y,64),pairs(x,64)[np.ix_(p,p)])
    assert distances(pairs(x,64),pairs(y,64)).argmin()==np.flatnonzero((PERM==np.argsort(p)).all(1))[0]
    np.testing.assert_allclose(f,signature(y[:,np.argsort(p)],w))
