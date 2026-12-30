import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(10)).reshape(32,6)
assert (a['seed']==np.arange(13700,13732)[:,None]).all()
assert (a['arm']==['joint','time','drift','shuffle','random','none']).all()
for k in ('mse','mae','bias'):
    print(k,a[k].mean(0))
for i in range(1,6):
    d = a['mse'][:,i]-a['mse'][:,0]
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['discovery_s'][:,0].sum(),a['source_s'][:,0].sum(),a['fit_s'].sum(),a['test_s'][:,0].sum(),a['pred_s'].sum())
