import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,3,4)
assert (a['seed']==np.arange(11200,11232)[:,None,None]).all()
assert (a['rate']==np.array([0,.5,1])[None,:,None]).all()
assert (a['name']==['contiguous','parity','raw','constant']).all()
for r in a.transpose(1,0,2):
    m = r['mse']
    d = m[:,0]-m[:,1]
    print(m.mean(0),d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
    print(r['slope'].mean(0)[:2],r['clipped'].sum(0)[:2],r['test_copies'].mean()/4096)
print(a['shared_s'][:,:,0].sum(),a['fit_s'].sum(),a['test_s'][:,:,0].sum(),a['pred_s'].sum(),a['audit_s'].max())
