import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(512,3,2)
assert (a['seed']==np.arange(419000,419512)[:,None,None]).all()
assert (a['rate'][:,:,0]==[.45,.75,.95]).all()
print(np.unique(a['mask']))
def risk(key):
    return abs(a[key]-a['truth']).mean(2)
for key in ('binary','frozen','alt','full'):
    print(key,risk(key).mean(0))
v = (risk('frozen')-risk('alt'))[:,[0,2]].mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,511))
