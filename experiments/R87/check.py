from run import RATES,np,posterior_variance
from itertools import product
from collections import defaultdict

for d in range(1,5):
    laws = []
    for e in RATES:
        law = defaultdict(float)
        for pairs in product(range(3),repeat=d):
            for p in .5+np.arange(-4,5)/64:
                prob = np.array([(1-p)**2,2*p*(1-p),p**2])[list(pairs)].prod()/9
                for order,flip in product(range(2),repeat=2):
                    obs = tuple(order^flip if k==1 else -1 for k in pairs)
                    law[pairs,obs] += .5*prob*(e if flip else 1-e)
        assert abs(sum(law.values())-1)<1e-12
        laws.append(law)
    assert max(abs(v-laws[1][k]) for k,v in laws[0].items())<1e-12
assert abs(posterior_variance(0)-RATES.var())<1e-12
