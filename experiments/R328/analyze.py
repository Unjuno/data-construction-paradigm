import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(16,7,9,4)
for k in a.dtype.names[5:10]:
    print(k,a[k].mean(),a[k].mean((0,2,3)))
d = (a['span']-a['learned']).mean((1,2,3))
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,15)*sem(d))
print(a['reads'][:,0,0,0].mean(),[a[k][:,0,0,0].sum() for k in ('setup_s','train_s','infer_s')],a['feat_s'].sum())
