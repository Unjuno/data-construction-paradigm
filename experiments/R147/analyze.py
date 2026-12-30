import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(9)).reshape(32,3,2)
assert (a['seed']==np.arange(14700,14732)[:,None,None]).all()
assert (a['arm']==np.array(['ordinary','invariant','augmented'])[None,:,None]).all()
assert (a['sensor']==['aligned','scrambled']).all()
for k in ('mse','base','excess'):
    print(k,a[k].mean(0))
r = a['mse']
print('mean of worst',r.max(2).mean(0))
for d in (r[:,0,1]-r[:,1,1],r[:,0,0]-r[:,1,0],r[:,2,1]-r[:,1,1]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['shared_s'][:,0,0].sum(),a['fit_s'][:,:,0].sum(0),a['cumulative_s'][:,:,-1].sum())
