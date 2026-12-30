import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
print('balanced',((a['left']+a['right'])/2).mean())
for k in ('peak','empty'):
    print(k,(a[k]==a['sign']).mean(),np.where(a[k]==1,a['right'],a['left']).mean())
d = (a['peak']-a['empty'])*(a['right']-a['left'])/2
v = d.mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,11)*sem(v))
for g in np.unique(a['gap']):
    print(g,d[a['gap']==g].mean())
print(a['reads'].mean(),[float(a[k][:,0].sum()) for k in a.dtype.names[-5:]])
