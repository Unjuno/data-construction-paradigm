import numpy as np
from scipy.stats import t,sem
import sys

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
for k in 'left right fixed blind informed accuracy'.split():
    print(k,a[k].mean())
v = (a['fixed']-a['blind']).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
for g in np.unique(a['gap']):
    b = a[a['gap']==g]
    print(g,b['accuracy'].mean(),(b['fixed']-b['blind']).mean())
print((a['pred']==0).mean(),a['seconds'].sum())
