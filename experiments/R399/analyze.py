import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,32,4)
for k in ('learned','constant','subgroup','half'):
    print(k,a[k].mean(),a[k].mean((0,1)))
v = (a['constant']-a['subgroup']).mean((1,2))
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
for i in range(4):
    print(np.unique(a['step'][:,:,i],return_counts=True))
print(a['seconds'].sum())
