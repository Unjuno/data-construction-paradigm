import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(1024,2,2,2)
assert (a['seed']==np.arange(422000,423024)[:,None,None,None]).all()
assert (a['drift']==np.arange(2)[:,None,None]).all()
assert (a['phase']==np.arange(2)[:,None]).all()
def risk(key):
    return abs(a[key]-a['truth']).mean((2,3))
for key in ('binary','repeated','complement','independent','full'):
    print(key,risk(key).mean(0))
for v in ((risk('repeated')-risk('complement'))*[1,-1]).T:
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,1023))
