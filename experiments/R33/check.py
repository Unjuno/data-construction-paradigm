from run import observations
from R32.run import np,small,joint
from itertools import product

for e in (0,.1,1):
    n = 8
    mass,t = observations(e,n)
    for i in range(8):
        p = (i+1)/(8*n)
        states = list(product([0,1],repeat=2))
        law = {(x,y):(p if x else 1-p)*((1-e)*(x==y)+e*(p if y else 1-p))
               for x,y in states}
        aligned = sum(law[x] for x in states if x[0]!=x[1])
        offset = sum(law[x]*law[y] for x in states for y in states if x[1]!=y[0])
        odd = sum(np.prod([law[z] for z in path]) for path in product(states,repeat=n//2)
                  if sum(map(sum,path))%2)
        assert abs(odd-t[8+i])<1e-12
        u,v = np.array([aligned]),np.array([offset])
        def pair(a,b):
            return joint(small(a,32*n//2),small(b,32*n//3))
        np.testing.assert_allclose((pair(u,v)+pair(v,u))[:,0]/2,mass[:,8+i],atol=1e-12)
