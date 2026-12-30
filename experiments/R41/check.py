from run import np,readouts
from R38.run import calibrate

rng = np.random.default_rng(77)
obs = rng.integers(8,size=(4,64))
labels = rng.random(obs.shape)
v = np.arange(16)//8
out = readouts(obs,labels,v,v)
for i,(x,y) in enumerate(zip(obs,labels)):
    np.testing.assert_allclose(out['full'][i],calibrate(x,y,16))
    np.testing.assert_allclose(out['coarse'][i],calibrate(v[x],y,2)[v])
    np.testing.assert_allclose(out['learned'][i,8:],y.mean())
    np.testing.assert_allclose(out['learned'][i],out['random'][i])
