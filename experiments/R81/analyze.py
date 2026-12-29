import sys
import numpy as np
from scipy.stats import t

a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,6,9)
assert (a['seed']==np.arange(8100,8132)[:,None,None]).all()
assert (a['ratio']==np.array([1,2,3,4,6,8])[None,:,None]).all()
assert (a['width'][:,:,:2]==1).all()
assert (a['keep'][:,:,:2]==[0,1]).all()
for k in ['label_error','target']:
    delta = a[k][:,:,0]-a[k][:,:,1]
    d = delta.mean(1)
    print(k,d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
    print('ratios',delta.mean(0))
for i in [0,1]:
    arm = a[:,:,i]
    print(i,(arm['late']==0).mean(),arm['transitions'].mean(),arm['missing'].mean())
for k in ['shared_s','search_s','fit_s','audit_s']:
    print(k,a[k].sum()/(9 if k in ['shared_s','search_s'] else 1))
