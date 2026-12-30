import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
assert (a['seed']==np.arange(4250000,4254096)).all()
for k in a.dtype.names[1:]:
    print(k,a[k].mean())
gain = a['single']-a['adaptive']
upgrade = a['single']-a['double']
print('crossover',upgrade.mean()/gain.mean())
for m in (8,16):
    v = gain-upgrade/m
    print(m,v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,4095))
