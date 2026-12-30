import numpy as np
from scipy.stats import t, sem
import sys

a = np.genfromtxt(sys.argv[1], names=True, delimiter=',').reshape(8,252,3)
assert (a['spacing']==[1,2,3]).all()
for k in ['learned','t2','oracle',*'abcde']:
    print(k,a[k].mean((0,1)))
v = (a['t2']-a['learned']).mean(1)
print(v.mean(0),v.mean(0)+np.array([[-1],[1]])*t.ppf(.975,7)*sem(v))
print('reads/fit',a['reads'][:,0,0].mean(),'seconds',[float(a[k][:,0,0].sum()) for k in a.dtype.names[-4:]])
