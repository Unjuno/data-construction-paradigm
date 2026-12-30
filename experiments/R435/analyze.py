import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert (a['rep']==np.arange(64)).all()
for k in ('s1','s16','sexact'):
    print(k,np.unique(a[k],return_counts=True))
for k in ('one','sixteen','exact','pure','residual'):
    print(k,a[k].mean(),sem(a[k]))
for k in ('pure','one'):
    v = a[k]-a['sixteen']
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,63))
