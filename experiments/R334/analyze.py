import numpy as np
from scipy.stats import t, sem
import sys

a = np.genfromtxt(sys.argv[1], names=True, delimiter=',').reshape(8,252,4)
assert (a['sign']==[1,1,-1,-1]).all() and (a['side']==[0,1,0,1]).all()
for k in ['learned','t2','oracle']:
    print(k,a[k].mean((0,1)))
v = (a['learned'][:,:,[0,3]]-a['learned'][:,:,[1,2]]).mean(1)
print(v.mean(0),v.mean(0)+np.array([[-1],[1]])*t.ppf(.9875,7)*sem(v))
print('reads/fit',a['reads'][:,0,0].mean(),'seconds',[float(a[k][:,0,0].sum()) for k in a.dtype.names[-4:]])
