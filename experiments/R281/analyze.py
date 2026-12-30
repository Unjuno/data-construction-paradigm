import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(8,128)
for k in a.dtype.names[1:7]:
    print(k,a[k].mean(1))
d = a['learned']-a['fixed']
print(d.mean(1),d.mean(1)+np.array([[-1],[1]])*t.ppf(.975,127)*sem(d,axis=1))
print(a['fit_s'][0,0],a['cumulative_s'][:,-1].sum())
