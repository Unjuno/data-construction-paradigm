import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64,3)
for k in ('order','law','drift'):
    x = a[k].mean(0)
    d = x[:,0]-x[:,1]
    print(k,a[k].mean(1),d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['seconds'].sum())
