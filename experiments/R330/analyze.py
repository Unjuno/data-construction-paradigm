import numpy as np
from scipy.stats import t, sem
import sys

a = np.genfromtxt(sys.argv[1], names=True, delimiter=',').reshape(16,252)
risks = np.stack([a[k] for k in 'abcde'], axis=-1)
for row, r in zip(a, risks):
    assert np.array_equal(r[np.arange(len(row)),row['chosen'].astype(int)],row['learned'])
    assert np.allclose(r[:,row['chosen'].astype(int)].mean(1),row['marginal'],rtol=0,atol=1e-12)
for k in ['learned','marginal','t2',*'abcde']:
    print(k,a[k].mean())
for k in ('marginal','t2'):
    v = (a[k]-a['learned']).mean(1)
    print(k,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,15)*sem(v))
print('counts',np.bincount(a['chosen'].astype(int).ravel(),minlength=5))
print('reads/fit',a['reads'][:,0].mean(),'total seconds', [float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
