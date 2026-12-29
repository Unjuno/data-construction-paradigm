from run import missing,np,RATES
from itertools import product
for e in RATES:
    for redraw in (True,False):
        prob = 0.
        for o,p,a,b in product(range(2),repeat=4):
            if (o^a)!=((p if redraw else o)^b):
                prob += .25*(e if a else 1-e)*(e if b else 1-e)
        assert abs(prob-(.5 if redraw else 2*e*(1-e)))<1e-12
for d in (1,2,3):
    miss = 0.
    for p in .5+np.arange(-4,5)/64:
        m = 2*p*(1-p)
        for x in product(range(2),repeat=2*d):
            if not all([any(x[:d]),any(x[d:])]):
                miss += m**sum(x)*(1-m)**(2*d-sum(x))/9
    assert abs(miss-missing(d))<1e-12
