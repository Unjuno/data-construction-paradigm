import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(3,9,128,3)
for k in ('single','split','oracle'):
    print(k,a[k].mean((1,2)))
d = (a['single']-a['split'])[2,:,:,1].mean(0)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['gen_s'][...,0].sum(),a['fit_s'].sum())
