from itertools import product
from run import np,world,adaptive

p,t = world(4)
for B in range(2,8):
    for cap in range(1,B//2+1):
        obs = {}
        for path in product(range(3),repeat=B):
            r = 0
            while r<cap:
                r += 1
                if path[r-1]==1:
                    break
            hit = path[r-1]==1
            j = sum(path[:B-r])
            w = np.ones(9)
            for pair in path:
                w *= ((1-p)**2,2*p*(1-p),p*p)[pair]
            key = r,hit,j
            obs[key] = obs.get(key,0)+w
        mse = probes = 0
        for (r,hit,j),w in obs.items():
            mu = t@w/w.sum()
            if not hit:
                mu[:] = mu.mean()
            mse += (w*(t-mu[:,None])**2).mean()
            probes += r*w.mean()
        np.testing.assert_allclose([mse,probes],adaptive(4,B,cap)[:2],rtol=0,atol=1e-12)
