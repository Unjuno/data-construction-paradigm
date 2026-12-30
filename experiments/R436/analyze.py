import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert (a['rep']==np.arange(64)).all()
for k in ('s1','s16','s4'):
    print(k,np.unique(a[k],return_counts=True))
for k in ('one','sixteen','four','pure'):
    print(k,a[k].mean(),sem(a[k]))
for k in ('one',):
    v = a[k]-a['sixteen']
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,63))
