import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=(0,1,*range(3,11))).reshape(32,7)
assert (a['seed']==np.arange(13600,13632)[:,None]).all()
assert (a['arm']==['learn','pool','shuffled','even','random','single','none']).all()
for k in ('mse','mae','bias'):
    print(k,a[k].mean(0))
for i in range(1,7):
    d = a['mse'][:,i]-a['mse'][:,0]
    print(i,d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if np.ptp(d)>0 else 'constant')
print(a['discovery_s'][:,0].sum(),a['shared_s'][:,0].sum(),a['fit_s'].sum(),a['test_s'][:,0].sum(),a['pred_s'].sum())
