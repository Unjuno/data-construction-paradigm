import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(256,3,3,2)
assert (a['seed']==np.arange(415000,415256)[:,None,None,None]).all()
assert (a['step']==[1,2]).all()
print(a['truth'][0,0])
def risk(k):
    return abs(a[k]-a['truth']).mean(-1)
for k in ('binary','reset','learned'):
    print(k,risk(k).mean(0))
v = (risk('binary')-risk('learned'))[:,1,2]
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
