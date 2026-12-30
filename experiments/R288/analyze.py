import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,8)
for k in ('learned','passive','constant','plugin'):
    d = abs(a[k]-a['truth']).mean(2)
    print(k,d.mean(0),d[:,1].mean()+np.array([-1,1])*t.ppf(.975,31)*sem(d[:,1]))
print(a['check'].max(),a['teacher_s'][:,0,0].sum(),a['train_s'][:,0,0].sum(),
      a['obs_s'][:,:,0].sum(),a['infer_s'][:,:,0].sum())
