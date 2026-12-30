import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(128,3)
for k in a.dtype.names[2:-1]:
    print(k,a[k].mean(0))
d = (a['dual']-a['repeat'])[:,-1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d),a['seconds'].sum())
