import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64)
for k in a.dtype.names[1:7]:
    d = a[k]
    print(k,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['gen_s'].sum(),a['infer_s'].sum())
