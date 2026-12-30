import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,2)
for k in ('single','mix','common','split'):
    print(k,a[k].mean(0),a[k].mean(),a[k+'_cut'].mean(0))
d = (a['mix']-a['single']).mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['train_s'][:,0].sum(),a['audit_s'][:,1].sum())
