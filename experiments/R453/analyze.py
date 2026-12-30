import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(3,8,256)
assert (a['size']==np.array([4,8,16])[:,None,None]).all()
assert (a['batch']==np.arange(8)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for k in a.dtype.names[3:]:
    print(k,a[k].mean((1,2)))
for v in (a['ridge']-a['root']).reshape(3,-1):
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
