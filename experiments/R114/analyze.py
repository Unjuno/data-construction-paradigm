import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,3)
assert (a['seed']==np.arange(11400,11432)[:,None,None]).all()
assert (a['shift']==np.array([0,1])[None,:,None]).all()
assert (a['name']==['parity','learn','rematch']).all()
for k in ('mse','mae','slope','cut4','cut12'):
    print(k,a[k].mean(0))
g = a['mse'][:,:,0]-a['mse'][:,:,1]
for d in [g[:,0],a['mae'][:,0,1]-a['mae'][:,0,0],g[:,0]-g[:,1],a['mse'][:,1,1]-a['mse'][:,1,2]]:
    print(d.mean(),*t.interval(.9834,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['shared_s'][:,0,0].sum(),a['fit_s'].sum(),a['test_s'][:,0,0].sum(),a['pred_s'].sum(),a['audit_s'].max())
print(a['search_s'].sum(0))
