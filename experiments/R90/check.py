from itertools import product
from run import np,law,estimate
for b in (2,3,4):
    dist = law(b,1)
    for h in range(b+1):
        for u in range(h+1):
            for i,e in enumerate((.05,.5)):
                p = sum(.5*e**sum(x)*(1-e)**(h-sum(x))
                        for x in product(range(2),repeat=h) for o in (0,1)
                        if sum(v^o for v in x)==u)
                assert abs(dist[h,u][i]/sum(dist[h,k][i] for k in range(h+1))-p)<1e-12
    exact = sum(.45**2/2*a*c*b1*d/(a*c+b1*d)
                for (a,b1),(c,d) in product(dist.values(),repeat=2))
    assert abs(np.log(estimate(dist,2,.001)/exact))<=.0005+1e-12
