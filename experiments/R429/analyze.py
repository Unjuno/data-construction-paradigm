import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(32,256)
assert (a['batch']==np.arange(32)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for k in a.dtype.names[3:]:
    print(k,a[k].mean()/20)
for k in ('p','y'):
    v = (a[k+'random']-a[k+'online']).ravel()/20
    print(k,v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
