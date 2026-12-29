import sys
import numpy as np
from scipy.stats import t,binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=(0,1,*range(3,11))).reshape(64,6)
assert (a['seed']==np.arange(13500,13564)[:,None]).all()
assert (a['arm']==['learn','pool','shuffled','even','random','single']).all()
for k in ('tv','mse','exact','setup_s','fit_s'):
    print(k,a[k].mean(0) if k in ('tv','mse') else a[k].sum(0))
u = a['tv'][:,0]
for d in (u,u-a['tv'][:,1],u-a['tv'][:,5]):
    print(d.mean(),t.interval(.975,63,loc=d.mean(),scale=d.std(ddof=1)/8) if np.ptp(d)>0 else 'constant')
print(binomtest(int(a['exact'][:,0].sum()),64).proportion_ci(confidence_level=.975))
print(a['audit_s'].sum())
