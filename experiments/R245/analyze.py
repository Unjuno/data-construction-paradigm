import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64,3)
for k in ('direct','balanced','varied'):
    print(k,a[k].mean((0,1)))
d = (a['varied']-a['direct'])[:,:,::2].mean((0,2))
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['train_s'][0,:,0].sum(),a['cumulative_s'][:,:,-1].sum())
