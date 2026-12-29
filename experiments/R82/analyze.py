import sys
import numpy as np
from scipy.stats import t

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,6,3)
assert (a['seed']==np.arange(8200,8232)[:,None,None]).all()
assert (a['ratio']==np.array([1,2,3,4,6,8])[None,:,None]).all()
assert (a['arm']==['aligned','permuted','deleted']).all()
assert (a['missing'][:,:,0]==a['missing'][:,:,1]).all()
for i in (1,2):
    d = a['target'][:,:,i]-a['target'][:,:,0]
    print(i,d.mean(0))
    for values in (d[:,0],d[:,1:].mean(1)):
        print(values.mean(),*t.interval(.975,31,loc=values.mean(),scale=values.std(ddof=1)/np.sqrt(32)))
print('no probes',(a['late']==0).mean(0))
print('label error',a['label_error'].mean((0,1)))
for k in ['shared_s','permute_s','fit_s','audit_s']:
    print(k,a[k].sum()/(3 if k in ['shared_s','permute_s'] else 1))
