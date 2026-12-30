from run import *
from itertools import product

class Replay:
    def __init__(self,x):
        self.x = iter(x)
    def binomial(self,n,p):
        return next(self.x)

pairs = np.array(list(product(range(3),repeat=8)))
for sign in (-1,1):
    steps = np.stack([(pairs==2)|((pairs==1)&(sign==1)),(pairs==2)|((pairs==1)&(sign==-1))],2)
    expected = ((2*steps.reshape(len(pairs),-1)-1).cumsum(1)>=3).any(1)
    np.testing.assert_array_equal(hits(Replay(pairs.T),4,np.zeros(len(pairs)),np.full(len(pairs),sign)),expected)
rng = np.random.default_rng(105)
p,t = reference(8)
for sign in (-1,1):
    prob = np.repeat(p,20000)
    order = np.full(len(prob),sign)
    x = observe(rng,8,prob,order)
    assert np.max(abs(x[:,0].reshape(9,-1).mean(1)-(2*p-1)))<.002
    measured = hits(rng,8,prob,order).reshape(9,-1).mean(1)
    assert np.max(abs(measured-t[int(sign<0)]))<.018
