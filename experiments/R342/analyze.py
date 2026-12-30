import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,504)
gaps = []
for prefix in ('','fine'):
    x = np.stack([a[prefix+k] for k in ('peak','empty')])
    acc = (x==a['sign']).mean(2)
    mae = np.where(x==1,a['right'],a['left']).mean(2)
    print(prefix,acc.mean(1),mae.mean(1))
    gaps.append(np.stack([acc[1]-acc[0],mae[0]-mae[1]]))
for v in gaps[0]-gaps[1]:
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,11)*sem(v))
print(a['fit'][:,0].sum(),a['infer'][:,0].sum())
