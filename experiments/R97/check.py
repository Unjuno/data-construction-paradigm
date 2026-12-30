from run import np,risks,prefixes,normalized
rng = np.random.default_rng(97)
v = rng.random((30,4))
w = prefixes()
for prior,risk in zip(w,risks(w,v)):
    posterior = normalized(v*prior)
    low = posterior[:,::2].sum(1)
    oracle = (4*(v@prior)/v.sum(1)*low*(1-low)*.45**2).mean()
    assert abs(oracle-risk)<1e-14
