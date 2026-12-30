import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,256)
assert (a['batch']==np.arange(16)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for k in a.dtype.names[2:]:
    print(k,a[k].mean())
for k,j in [('yFixed','yCycle'),('yCycle','yShort')]:
    v = (a[k]-a[j]).ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
