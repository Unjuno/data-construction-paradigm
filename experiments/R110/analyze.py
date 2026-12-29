import numpy as np
import sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,6)
assert (a['seed']==np.arange(11000,11032)[:,None]).all()
assert (a['arm']==['raw','hand','shrink','frozen','constant','oracle']).all()
m = a['mse']
np.testing.assert_allclose(m[:,1],m[:,3],atol=1e-12,rtol=0)
print(m.mean(0),a['mae'].mean(0),a['c'].mean())
for i in (0,1,4,5):
    d = m[:,i]-m[:,2]
    print(i,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['train_s'][:,0].sum(),a['fit_s'].sum(),a['test_s'][:,0].sum(),a['predict_s'].sum(),a['audit_s'].max())
