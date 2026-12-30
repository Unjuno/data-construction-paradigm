import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,6)
assert (a['seed']==np.arange(14700,14732)[:,None,None]).all()
assert (a['scrambled']==np.array([0,1])[None,:,None]).all()
assert (a['arm']==['soft','hard','equal','ordinary','invariant','known']).all()
r = a['mse'].mean(1)
print(r.mean(0),a['mse'].mean(0))
for i in (1,2,5):
    d = r[:,i]-r[:,0]
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('sample minus exact',(a['mse']-a['exact'])[:,:,3:5].mean(0))
print(a['setup_s'].max(),a['diag_s'][:,0,0].sum(),a['test_s'][:,0,0].sum(),a['pred_s'][:,:,0].sum())
