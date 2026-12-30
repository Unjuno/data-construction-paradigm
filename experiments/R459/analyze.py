import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,256)
assert (a['batch']==np.arange(16)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for k in a.dtype.names[4:]:
    print(k,a[k].mean())
v = (a['baseA']-a['shiftA']).ravel()
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
