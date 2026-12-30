import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
assert np.array_equal(a['seed'][:,0],np.arange(347000,347012))
base = (a['left']+a['right'])/2
print('balanced',base.mean())
risk,agree = {},{}
for k in ('direction','learned','shuffled'):
    side = np.sign(a[k])
    risk[k] = base+side*(a['right']-a['left'])/2
    agree[k] = (1+side*a['sign'])/2
    print(k,risk[k].mean(),agree[k].mean())
for values in (risk,agree):
    v = (values['direction']-values['learned']).mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,11)*sem(v))
for g in np.unique(a['gap']):
    print(g,(risk['direction']-risk['learned'])[a['gap']==g].mean())
print(a['base'].mean(),a['reads'].mean()-1920*1024,[float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
