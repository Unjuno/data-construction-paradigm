import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(1024,3)
for k in a.dtype.names[2:10]:
    print(k,a[k].mean(0))
d = (a['fixed']-a['selected'])[:,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,1023)*sem(d))
print(a['gen_s'][:,0].sum(),a['decision_s'].sum())
