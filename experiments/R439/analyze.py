import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(64,2)
assert (a['rep']==np.arange(64)[:,None]).all()
assert (a['pattern']==[0,1]).all()
assert (a['best'][:,0]==a['best'][:,1]).all()
print(np.unique(a['best'][:,0],return_counts=True))
for k in ('m0','m1','m2','rows','pool','chosen'):
    print(k,a[k].mean(0))
for v in ((a['rows']-a['chosen'])*[1,-1]).T:
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,63))
