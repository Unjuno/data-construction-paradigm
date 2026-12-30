import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,usecols=(0,1,3,4,5,6,7,8)).reshape(128,3)
for k in ('recovered','learned','fixed','oracle'):
    print(k,a[k].mean(0))
d = (a['learned']-a['fixed'])[:,-1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['gen_s'].sum(),a['fit_s'].sum())
