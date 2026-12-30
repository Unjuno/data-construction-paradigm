import numpy as np
import sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
for k in ('mass','leaf','overlap'):
    print(k,a[k][:,0])
for k in ('leaves','unit'):
    v = (a[k]-a['selected']).mean(1)
    print(k,a[k].mean(),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,7)*sem(v))
print('selected',a['selected'].mean())
print([float(a[k][:,0].sum()) for k in a.dtype.names[-3:]])
