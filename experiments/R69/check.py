from run import np,GRIDS,gates
from R51.run import world
from itertools import product
p,t = world(4)
grid = GRIDS[2]
mass,stop,more = gates(4,6,2,3)
for d,ref in ((2,stop),(3,more)):
    obs = {}
    for path in product(range(3),repeat=6-d):
        w = np.ones(9)
        for pair in path:
            w *= ((1-p)**2,2*p*(1-p),p*p)[pair]
        h = path[:d].count(1)
        for signs in product((-1,1),repeat=h):
            a = np.ones((2,len(grid)))
            for s in signs:
                a *= np.array([1-grid,grid]) if s==1 else np.array([grid,1-grid])
            m = path[:2].count(1)
            key = m,abs(sum(signs[:m])),sum(path),h,sum(signs)
            obs[key] = obs.get(key,0)+a.mean(1)[:,None]*w
    risk = np.zeros_like(ref)
    for key,w in obs.items():
        risk[key[:2]] += (w*(t-(w*t).sum()/w.sum())**2).mean()
    np.testing.assert_allclose(risk,ref,atol=1e-12,rtol=0)
