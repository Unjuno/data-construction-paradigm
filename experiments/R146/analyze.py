import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,4,3)
assert (a['seed']==np.arange(14600,14632)[:,None,None]).all()
assert (a['arm']==np.array(['local','excluded','duplicate','random0'])[None,:,None]).all()
assert (a['sensor']==['aligned','reversed','scrambled']).all()
for k in ('mse','base','excess','raw_tv','bit_tv'):
    v = a[k]
    np.testing.assert_allclose(v[:,:,0],v[:,:,1],atol=1e-12,rtol=0)
    print(k,v.mean(0)[:,[0,2]])
    if k in ('mse','base','excess'):
        d = v[:,0,2]-v[:,0,0]
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['training_s'].max(),a['predict_s'][:,:,0].sum(),a['audit_s'].sum())
