import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,6)
assert (a['seed']==np.arange(11100,11132)[:,None]).all()
assert (a['arm']==['raw','shrink','learn','total','constant','oracle']).all()
print(a['mse'].mean(0),a['mae'].mean(0))
for i in (1,0,3,4,5):
    d = a['mse'][:,2]-a['mse'][:,i]
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print([a[k].mean() for k in ('s','n','total')],a['clipped'][:,0].sum())
print(a['train_s'][:,0].sum(),a['fit_s'].sum(),a['test_s'][:,0].sum(),a['predict_s'].sum(),a['audit_s'].max())
