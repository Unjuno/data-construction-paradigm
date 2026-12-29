import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,7)
assert (a['seed']==np.arange(10900,10932)[:,None]).all()
assert (a['arm']==['grid','learn','fixed','hand','shuffle','constant','oracle']).all()
for k in ('mse','mae','a'):
    print(k,a[k].mean(0))
for i in (0,2,3,4,5,6):
    d = a['mse'][:,i]-a['mse'][:,1]
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('a sd',a['a'][:,1].std(ddof=1))
for k in ('train_s','fit_s','test_s','predict_s'):
    print(k,a[k].sum(0))
print(a['audit_s'].max())
