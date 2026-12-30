import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert (a['rep']==np.arange(256)).all()
for k in ('s1','s16','s4'):
    print(k,np.unique(a[k],return_counts=True))
for k in ('one','sixteen','four','pure'):
    print(k,a[k].mean(),sem(a[k]))
for k in ('one',):
    v = a[k]-a['sixteen']
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,255))
for k in ('s1','s4','s16'):
    ids = a[k].astype(int)
    print(k,((ids%2==0)&(ids<30)).sum(),(ids%2==1).sum(),(ids==30).sum(),(ids==14).sum())
loo = (v.sum()-v)/(len(v)-1)
print(np.median(v),loo.min(),loo.max())
