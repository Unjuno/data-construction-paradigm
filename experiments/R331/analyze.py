import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1], names=True, delimiter=',').reshape(16,252)
v = {}
for k in a.dtype.names[-4:]:
    v[k] = (a[k]-a['learned']).mean(1)
    print(k, v[k].mean())
x = v['both']-.5*v['global']
print(x.mean(),x.mean()+np.array([-1,1])*t.ppf(.975,15)*sem(x))
print(v['both'].mean()/v['global'].mean())
for g in np.unique(a['gap']):
    print(g,(a['both']-a['learned'])[a['gap']==g].mean())
