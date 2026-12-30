from itertools import product
from run import np,GRIDS,false_common

for grid in (GRIDS[-1],np.array([0.,1.])):
    for d in range(1,5):
        probs = []
        for p in .5+np.arange(-4,5)/64:
            m = 2*p*(1-p)
            for e in grid:
                w = np.array([1-m,m*e,m*(1-e)])
                probs.append(sum(w[list(path)].prod() for path in product(range(3),repeat=d)
                                 if 1 not in path or 2 not in path))
        assert abs(np.mean(probs)-false_common(d,grid))<1e-12
