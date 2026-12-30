import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,504)
assert np.array_equal(a['seed'][:,0],np.arange(343000,343016))
assert (a['oracle']<=a['correct']).all()
for k in ('balanced','correct','duplicate','oracle'):
    print(k,a[k].mean())
v = ((a['balanced']+a['oracle'])/2-a['correct']).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,15)*sem(v))
for g in [None,*np.unique(a['gap'])]:
    b = a if g is None else a[a['gap']==g]
    print(g,(b['balanced']-b['correct']).sum()/(b['balanced']-b['oracle']).sum(),
          np.unique(b['outcome'],return_counts=True)[1])
