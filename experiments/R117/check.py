from run import np,probabilities,passage
from itertools import product
p = np.array([.375,.5,.625])
a = probabilities(p)
for rho in (0,.6,1):
    hit = np.zeros((2,len(p)))
    for path in product(range(3),repeat=8):
        w = a[:,path[0]].copy()
        for i,j in zip(path,path[1:]):
            w *= rho*(i==j)+(1-rho)*a[:,j]
        for i in (0,1):
            steps = [v for j in path for v in sorted([1]*j+[-1]*(2-j),reverse=i==0)]
            if np.cumsum(steps).max()>=3:
                hit[i] += w
    np.testing.assert_allclose(hit,passage(4,p,rho),atol=1e-12,rtol=0)
