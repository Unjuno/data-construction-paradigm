import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,2,5)
assert (a['seed']==np.arange(12800,12832)[:,None,None,None]).all()
assert (a['arm']==np.array(['frozen','affine'])[None,None,:,None]).all()
assert (a['rho']==[0,.15,.3,.45,.6]).all()
for k in ('mse','ideal','excess','bias'):
    print(k,a[k].mean((0,1)))
for d in (a['mse'][:,:,0]-a['mse'][:,:,1]).mean(1).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['train_s'].max(),a['audit_s'][:,:,:,0].sum())
