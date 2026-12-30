import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3,9,4)
for k in ('mae','covered'):
    print(k,a[k].mean((0,2)))
x = a['mae'][:,2].mean(1)
d = x[:,0]-x[:,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d),a['fit_s'][...,0].sum())
