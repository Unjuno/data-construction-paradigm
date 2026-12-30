import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
for k in ('fine','matched','fixed','varied','overlap'):
    print(k,a[k].mean())
for k in ('matched','fine'):
    v = (a[k]-a['varied']).mean(1)
    print(k,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,7)*sem(v))
for g in np.unique(a['gap']):
    print(g,[float(a[k][a['gap']==g].mean()) for k in ('fine','matched','fixed','varied')])
print(a['generation'][:,0].sum(),np.array([a[k][:,0].sum() for k in a.dtype.names[-9:]]).reshape(3,3).sum(0))
