import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,2,4)
for k in ('mix','error','score'):
    print(k,a[k].mean(0),a[k].mean((0,1)))
d = (a['score']-a['mix'])[:,:,2].mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['train_s'][:,0,0].sum(),a['audit_s'][:,:,0].sum(),a['cal_s'][:,:,0].sum())
