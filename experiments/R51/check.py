from itertools import product
from run import np,world,evaluate,unresolved,counts

p,t = world(4)
for B in range(2,8):
    for r in range(B//2+1):
        m = np.zeros((2*(B-r)+1,2,9))
        for bits in product((0,1),repeat=2*(B-r)):
            hit = int(any(bits[2*i]!=bits[2*i+1] for i in range(r)))
            j = sum(bits)
            m[j,hit] += p**j*(1-p)**(len(bits)-j)
        np.testing.assert_allclose(m[:,0],unresolved(p,B,r),atol=1e-12)
        np.testing.assert_allclose(m.sum(1),counts(p,2*(B-r)),atol=1e-12)
        total = 0.
        for row in m:
            for hit,w in enumerate(row):
                if w.sum():
                    avg = t@w/w.sum()
                    if not hit:
                        avg[:] = avg.mean()
                    total += ((t-avg[:,None])**2*w).sum()/18
        assert abs(total-evaluate(4,B,r)[0])<1e-12
