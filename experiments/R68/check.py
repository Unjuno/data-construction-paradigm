from itertools import product
from run import GRIDS,trial,np
from R53.run import world

p,t = world(4)
for d in (0,1,2):
    drift,*terms = trial(4,4,d)
    for grid,order in zip(GRIDS,terms[:3]):
        obs = {}
        for path in product(range(3),repeat=4-d):
            w = np.ones(9)
            for j in path:
                w *= ((1-p)**2,2*p*(1-p),p*p)[j]
            h = path[:d].count(1)
            for signs in product((0,1),repeat=h):
                a = np.ones((2,len(grid)))
                for s in signs:
                    a *= np.array([1-grid,grid]) if s else np.array([grid,1-grid])
                key = (sum(path),h,sum(signs))
                obs[key] = obs.get(key,0)+a.mean(1)[:,None]*w
        risk = sum((m*(t-(m*t).sum()/m.sum())**2).mean() for m in obs.values())
        assert abs(risk-drift-order)<1e-12
