from run import *
from itertools import product
prob = np.array([[.1,.2,.3,.4]])
x = np.zeros((5,5))
for s in product(range(4),repeat=4):
    x[sum(i//2 for i in s),sum(i%2 for i in s)] += prob[0,list(s)].prod()
np.testing.assert_allclose(counts(prob,4)[0],x,atol=1e-14,rtol=0)
