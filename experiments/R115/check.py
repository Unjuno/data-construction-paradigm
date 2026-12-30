from itertools import product
from scipy.stats import binom
from run import np,counts
for p in (.35,.5,.6):
    a = binom.pmf(np.arange(3),2,p)
    for q in (0,.5,1):
        hist = np.zeros((2,9))
        for seq in product(range(3),repeat=4):
            w = np.prod([a[i]*((1-q)*a[j]+q*(i==j)) for i,j in zip(seq[::2],seq[1::2])])
            hist[int(1 not in seq),sum(seq)] += w
        np.testing.assert_allclose(hist,counts(p,q,2),atol=1e-14,rtol=0)
    np.testing.assert_allclose(sum(counts(p,0,64)),binom.pmf(np.arange(257),256,p),atol=1e-13,rtol=0)
