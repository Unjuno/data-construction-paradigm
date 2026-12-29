import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(13)).reshape(32,19)
assert (a['seed']==np.arange(14000,14032)[:,None]).all()
assert (a['arm']==['local','excluded','duplicate']+[f'random{i}' for i in range(16)]).all()
for k in ('marginal','full','H_full','I_full','I_extra'):
    print(k,a[k][:,:3].mean(0),a[k][:,3:].mean())
r = a['full']
for v in (r[:,1],r[:,3:].mean(1)):
    d = v-r[:,0]
    print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['fit_s'].sum(0)[:2],a['audit_s'].sum())
