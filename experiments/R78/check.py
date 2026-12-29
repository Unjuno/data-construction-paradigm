from itertools import product
from collections import defaultdict
from run import np,lookup,fractions,label
from R77.run import realized,world

ref = defaultdict(lambda:[0,0])
for path in product((0,1),repeat=16):
    for orientation in (0,1):
        steps = [v for j in range(0,16,2) for v in sorted(path[j:j+2],reverse=orientation==0)]
        mixed = any(steps[j]!=steps[j+1] for j in range(0,16,2))
        if not mixed and orientation==1:
            continue
        hit = max(np.cumsum(2*np.array(steps)-1))>=3
        ref[sum(steps),orientation if mixed else 2][int(hit)] += 1
assert dict(ref)==lookup(4)
p,t = world(8)
counts = lookup(8)
tab = fractions(counts,8)
for i in (0,1):
    mass = [(j,o,sum(a)*p**j*(1-p)**(64-j)) for (j,o),a in counts.items() if o in (i,2)]
    np.testing.assert_allclose(sum(w for j,o,w in mass),1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(sum(w*tab[j,o] for j,o,w in mass),t[i],atol=1e-12,rtol=0)
p = np.tile(p,100)
y = np.arange(len(p))%2
np.testing.assert_array_equal(label(np.random.default_rng(9),p,y,tab)[0],realized(np.random.default_rng(9),p,y))
