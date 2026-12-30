import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(16,3,256)
assert (a['batch']==np.arange(16)[:,None,None]).all()
assert (a['path']==np.arange(256)).all()
assert (a['n']==np.array([32,128,512])[:,None]).all()
for k in a.dtype.names[3:]:
    print(k,a[k].mean((0,2)))
for i in (0,2):
    v = (a['ridge']-a['root'])[:,i].ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
