import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8',usecols=range(9)).reshape(32,4,2)
assert (a['seed']==np.arange(14400,14432)[:,None,None]).all()
assert (a['arm']==np.array(['local','excluded','duplicate','random0'])[None,:,None]).all()
assert (a['phase']==[0,1]).all()
for k in ('mse','mae','bias'):
    print(k,a[k].mean(0))
r = a['mse']
for d in (r[:,1,1]-r[:,0,1],r[:,1,0]-r[:,0,0],r[:,0,1]-r[:,0,0]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['training_s'].max(),a['test_s'][:,0,0].sum(),a['pred_s'].sum())
