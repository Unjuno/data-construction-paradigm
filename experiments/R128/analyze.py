import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,2,2)
assert (a['seed']==np.arange(12800,12832)[:,None,None,None]).all()
assert (a['L']==np.array([44,48])[None,:,None,None]).all()
assert (a['paths']==np.array([128,2048])[None,None,:,None]).all()
assert (a['arm']==['frozen','affine']).all()
for k in ('table','regret','bias','total'):
    print(k,a[k].mean((0,1)))
for i in (0,1):
    d = (a['total'][:,:,i,0]-a['total'][:,:,i,1]).mean(1)
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['train_s'][:,0,0,0].sum(),a['fit_s'][:,:,:,0].sum(),
      a['select_s'].sum(),a['reference_s'].max(),a['audit_s'].sum())
