import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,2)
assert (a['seed']==np.arange(10200,10232)[:,None,None]).all()
assert (a['cutoff']==[0,-125]).all()
assert (a['beta']==np.array([0,1])[None,:,None]).all()
for k in ['accuracy','risk']:
    x = a[k].mean(1)
    d = x[:,0]-x[:,1]
    print(k,x.mean(0),d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['shared_s'].sum()/2)
