from run import np,sample,posterior,reference
rng = np.random.default_rng(109)
for L in (4,28):
    x,p,o,k = sample(rng,L,50000)
    noise = x[:,0]-(2*p-1)
    assert abs(noise.mean())<.0015
    assert abs(noise.var()-np.mean(p*(1-p))/64)<.00012
p,t = reference(8)
tab = posterior(p,t)
np.testing.assert_allclose(tab[:,2],tab[:,:2].mean(1),atol=1e-12)
