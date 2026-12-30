import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(512,4,2,2)
assert (a['seed']==np.arange(421000,421512)[:,None,None,None]).all()
assert (a['drift']==np.arange(4)[:,None,None]).all()
assert (a['phase']==np.arange(2)[:,None]).all()
def risk(key):
    return abs(a[key]-a['truth']).mean((2,3))
for key in ('binary','random','selected','independent','full'):
    print(key,risk(key).mean(0))
for k in ('ov0','ov1','ov2'):
    print(k,a[k].mean((0,2,3)))
for v in (risk('random')-risk('selected')).reshape(512,2,2).mean(2).T:
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,511))
