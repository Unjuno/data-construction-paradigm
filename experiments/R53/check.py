from run import np,world,components,score,variance
from itertools import product

p,t = world(4)
B,r = 6,3
for stop in (False,True):
    parts = components(4,B,r,stop)
    for e in (0,.05,.5):
        obs = {}
        for path in product(range(3),repeat=B):
            d = path.index(1)+1 if stop and 1 in path[:r] else r
            h = path[:d].count(1)
            w = np.ones(9)
            for j in path:
                w *= ((1-p)**2,2*p*(1-p),p*p)[j]
            for reports in product(range(2),repeat=h):
                k = sum(reports)
                key = d,h,k,sum(path[:B-d])
                likelihood = np.array([(1-e)**k*e**(h-k),e**k*(1-e)**(h-k)])
                obs[key] = obs.get(key,0)+likelihood[:,None]*w
        mse = 0.
        for m in obs.values():
            if m.sum():
                mse += (m*(t-(m*t).sum()/m.sum())**2).mean()
        assert abs(mse-score(parts,e))<1e-12
for h in range(9):
    assert abs(variance(h,.5)-.25)<1e-12
