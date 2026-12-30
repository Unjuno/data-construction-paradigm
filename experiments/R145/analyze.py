import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert list(a['seed'])==list(range(14400,14432))
for k in a.dtype.names[1:-2]:
    print(k,a[k].mean())
d = a['shifted']-a['aligned']
print('increases',sum(d>0),'extremes',d.min(),d.max())
for v in [abs(d),d,a['base1']-a['base0'],a['excess1']-a['excess0']]:
    print(v.mean(),*t.interval(.95,31,loc=v.mean(),scale=v.std(ddof=1)/np.sqrt(32)))
print(a['training_s'].max(),a['audit_s'].sum())
