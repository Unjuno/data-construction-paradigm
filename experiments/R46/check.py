from itertools import product
from run import np,observe,world

p = np.tile(world(1024)[0],4)
for mode in ('odd','total','joint'):
    ref = np.zeros((16,32))
    for path in product(range(4),repeat=5):
        weight = np.ones(32)
        counts = []
        for j,pair in enumerate(path):
            u,v = divmod(pair,2)
            counts.append(u+v)
            repeated = np.arange(32)//8 == (1 if j<3 else 3)
            second = p if v else 1-p
            weight *= (p if u else 1-p)*np.where(repeated,.9*(u==v)+.1*second,second)
        index = dict(odd=counts.count(1),total=sum(counts),
                     joint=4*min(3,counts.count(1))+min(3,counts.count(2)))[mode]
        ref[index] += weight
    np.testing.assert_allclose(ref,observe(mode,3,2),atol=1e-12,rtol=0)
