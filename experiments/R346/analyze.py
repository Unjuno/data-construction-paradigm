import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
assert np.array_equal(a['seed'][:,0],np.arange(343000,343008))
base = (a['left']+a['right'])/2
print('balanced',base.mean())
risk = {}
for k in ('duplicate','learned','shuffled'):
    side = np.sign(a[k])
    risk[k] = base+side*(a['right']-a['left'])/2
    print(k,risk[k].mean(),(1+side*a['sign']).mean()/2)
v = (risk['duplicate']-risk['learned']).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
for g in np.unique(a['gap']):
    print(g,(risk['duplicate']-risk['learned'])[a['gap']==g].mean())
print(a['base'].mean(),a['reads'].mean(),[float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
