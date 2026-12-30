import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3,9)
for k in a.dtype.names[7:13]:
    print(k,a[k].mean((0,2)),a[k].mean())
d = (a['dom16']-a['val48']).mean((1,2))
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['missing'].mean(),a['seconds'].sum(),np.bincount(a['i2'].astype(int).ravel()))
