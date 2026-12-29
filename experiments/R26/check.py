from run import probs,world,np
from itertools import product

p,_ = world(16)
for b in (2,4,8,16):
    q,z = probs(p,b)
    for offset,expected in enumerate((q,z)):
        prob = np.zeros(8)
        pairs = b//2+offset
        for bits in product([0,1],repeat=pairs):
            seq = np.repeat(bits,2)[offset:offset+b]
            if seq.sum()%2:
                prob += p**sum(bits)*(1-p)**(pairs-sum(bits))
        np.testing.assert_allclose(prob,expected[8:],atol=1e-14)
