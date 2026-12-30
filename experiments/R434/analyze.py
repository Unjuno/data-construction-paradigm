import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(32,31)
assert (a['rep']==np.arange(32)[:,None]).all()
assert (a['arm']==np.arange(31)).all()
for k in ('fast','slow'):
    print(k,np.unique(a[k].argmin(1),return_counts=True),a['test_'+k][:,0].mean())
v = (a['test_slow']-a['test_fast'])[:,0]
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,31))
