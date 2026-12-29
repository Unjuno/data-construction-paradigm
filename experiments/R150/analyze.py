import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(14700,14732)[:,None]).all()
assert (a['scrambled']==[0,1]).all()
for k in a.dtype.names[2:11]:
    print(k,a[k].mean(0),a[k].mean())
for k in ('equal','shuffle','known'):
    d = (a[k]-a['reused']).mean(1)
    print(k,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['gen_s'][:,0].sum(),a['pred_s'].sum(),a['route_s'].sum())
