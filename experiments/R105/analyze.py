import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,5)
assert (a['seed']==np.arange(10500,10532)[:,None]).all()
assert (a['arm']==['raw','scaled','blind','shuffle','constant']).all()
for k in ('mse','mae','bias'):
    print(k,a[k].mean(0))
for i in (0,2):
    d = a['mse'][:,i]-a['mse'][:,1]
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['train_s'][:,0].sum(),a['fit_s'].sum(),a['sample_s'][:,0].sum(),a['predict_s'].sum(),a['reference_s'][0,0])
