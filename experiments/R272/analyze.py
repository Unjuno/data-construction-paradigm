import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(512,3)
for k in a.dtype.names[8:14]:
    print(k,a[k].mean(0))
d = (a['learned']-a['ends'])[:,-1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,511)*sem(d))
print(a['gen_s'][:,0].sum(),a['fit_s'].sum())
