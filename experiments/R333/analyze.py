import numpy as np
from scipy.stats import t, sem
import sys

a = np.genfromtxt(sys.argv[1], names=True, delimiter=',', dtype=None, encoding='utf8').reshape(8,252,5)
assert (a['sensor']==['fine','duplicate','random','left','right']).all()
for k in ['learned','t2','oracle']:
    print(k,a[k].mean((0,1)))
v = (a['learned'][:,:,1]-a['learned'][:,:,2]).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
print('reads/fit',a['reads'][:,0,0].mean(),'seconds',[float(a[k][:,0,0].sum()) for k in a.dtype.names[-4:]])
