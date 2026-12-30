import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,2)
for k in ('single','mix','interp','wrong'):
    print(k,a[k].mean(0),a[k].mean(),a[k+'_cut'].mean(0))
for k in ('single','mix'):
    d = a['interp']-a[k]
    print(k,d.mean(0),d.mean(0)+np.array([[-1],[1]])*t.ppf(1-.025/4,63)*sem(d))
print(a['train_s'][:,0].sum(),a['audit_s'].sum())
