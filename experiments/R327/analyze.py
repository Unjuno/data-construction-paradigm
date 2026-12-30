import numpy as np
import sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,7,9)
for k in ('filtered','joint','known'):
    print(k,a[k].mean())
for h,b in [('h','b'),('inferred','anchor')]:
    print((a[h]==a['gap']).mean(),abs(a[b]-a['shift']).mean())
d = (a['filtered']-a['joint']).mean((1,2))
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print([a[k].sum() for k in a.dtype.names[-3:]])
