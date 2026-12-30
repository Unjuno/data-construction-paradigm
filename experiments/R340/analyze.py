import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
for k in ('peak','centered','canonical'):
    print(k,(a[k]==a['sign']).mean(),np.where(a[k]==1,a['right'],a['left']).mean())
    if k!='canonical':
        v = ((a[k]-a['canonical'])*(a['right']-a['left'])/2).mean(1)
        print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,11)*sem(v))
print(a['mismatch'].sum(),[float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
