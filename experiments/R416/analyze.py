import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(4,3,2,512)
assert (a['seed']==np.arange(416000,416512)).all()
assert (a['n']==np.array([4,16,64])[:,None,None]).all()
def risk(k):
    return abs(a[k]-a['truth']).mean(2)
for k in ('binary','raw','pool'):
    print(k,risk(k).mean(-1))
for v in (risk('binary')-risk('raw'))[[0,3],1]:
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,511)*sem(v))
