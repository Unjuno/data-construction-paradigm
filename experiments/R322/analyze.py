import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,7,9)
for k in ('far','silent','span','single','dominant','val48'):
    print(k,a[k].mean((0,2)),a[k][:,:3].mean())
for k in ('dominant','val48'):
    d = (a[k]-a['span'])[:,:3].mean((1,2))
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['seconds'].sum(),a['missing'].mean())
