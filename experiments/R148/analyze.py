import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,4)
assert (a['seed']==np.arange(14700,14732)[:,None]).all()
assert (a['n']==[1,8,64,256]).all()
for k in ('ordinary_clean','ordinary_scrambled','routed','fixed','random','informed'):
    print(k,a[k].mean(0))
for d in (a['fixed']-a['routed']).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['simulation_s'][:,0].sum())
