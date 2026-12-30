import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==73
for q in (0,.5,1):
    u,v,w = a[(a['q']==q)&(a['seed']==-1)]
    assert u['arm']=='mean' and v['arm']=='median'
    print(q,u['mae']-v['mae'],v['mse']-u['mse'],u['mse'],v['mae'])
x = a[a['seed']>=0].reshape(32,2)
assert (x['arm']==['parity','learn']).all()
for k in ('mse','mae','distance_mean','distance_median'):
    d = x[k][:,0]-x[k][:,1]
    print(k,x[k].mean(0),d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['cumulative_s'].max())
