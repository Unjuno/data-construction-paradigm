import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
for k in ('joint','disrupted','marginal','overlap'):
    print(k,a[k].mean())
v = (a['disrupted']-a['joint']).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
for g in np.unique(a['gap']):
    b = a[a['gap']==g]
    print(g,b['joint'].mean(),b['disrupted'].mean(),b['marginal'].mean())
print([float(a[k][:,0].sum()) for k in a.dtype.names[-5:]])
