import numpy as np
from run import observe, lap, train, features

rng = np.random.default_rng(99)
x = rng.normal(size=(32,24))
q,v,h = np.split(x,3,1)
y = observe(x,1)
u = v + .2*lap(q)
np.testing.assert_allclose(y['heat'].sum(1)+y['kinetic'].sum(1),
                           (h+.5*u**2).sum(1))
np.testing.assert_allclose(y['position'], q+.188*u)
np.testing.assert_allclose(observe(-x)['velocity'], -observe(x)['velocity'])
np.testing.assert_allclose(observe(-x)['kinetic'], observe(x)['kinetic'])
np.testing.assert_allclose(observe(x)['strain'].sum(1),0,atol=1e-12)
w = rng.normal(size=(24,32))
a = rng.normal(size=(32,8))
direction = rng.normal(size=w.shape)
grad = (w-train(x,v,w,a,[np.arange(32)]))/.04


def loss(e):
    return ((features(x,w+e*direction)@a-v)**2).sum()/64


np.testing.assert_allclose((loss(1e-6)-loss(-1e-6))/2e-6,(grad*direction).sum(),rtol=1e-6)
