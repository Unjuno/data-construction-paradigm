import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,2,3,256)
assert (a['batch']==np.arange(16)[:,None,None,None]).all()
assert (a['law']==np.arange(2)[:,None,None]).all()
assert (a['n']==np.array([16,64,256])[:,None]).all()
assert (a['path']==np.arange(256)).all()
print((a['best']==a['oracle']).mean((0,3)))
def risk(k):
    return abs(a[k]-a['truth'])
for k in ('rows','frozen','chosen','correct','fact'):
    print(k,risk(k).mean((0,3)))
for k in ('frozen','rows'):
    v = (risk(k)-risk('chosen'))[:,0,2].ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
