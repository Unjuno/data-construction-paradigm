import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(5,128)
for k in a.dtype.names[1:8]:
    print(k,a[k].mean(1))
for k in ('frozen','fixed'):
    d = (a['adapted']-a[k])[3]
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
print(a['fit_s'][0,0],a['cal_s'].sum())
