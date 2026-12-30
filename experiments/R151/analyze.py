import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2)
assert (a['seed']==np.arange(14700,14732)[:,None]).all()
assert (a['scrambled']==[0,1]).all()
print(a['c0'].mean(),a['c1'].mean(),a['constant'].mean())
for k in ['fitted','reused','fixed','equal','known']:
    print(k,a[k].mean(0),a[k].mean(),a[k].max(1).mean())
    if k!='fitted':
        d = (a[k]-a['fitted']).mean(1)
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
u,v = (a['reused']-a['fitted']).mean(0)
print('crossover',u/(u-v) if u*v<0 else 'none')
print(a['setup_s'].max(),a['training_s'][:,0].sum(),a['fit_s'][:,0].sum(),a['test_s'][:,1].sum())
