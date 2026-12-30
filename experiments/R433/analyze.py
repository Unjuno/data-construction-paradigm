import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',')
source,b = a[:31],a[31:]
assert (source['test']==0).all() and (b['test']==1).all()
assert (b['index']==np.arange(8192)).all()
best = source[source['loss'].argmin()]
print(best)
for k in ('k','type'):
    assert (b[k]==best[k]).all()
for k in ('loss','pure','manual','full'):
    print(k,b[k].mean())
for k in ('loss','manual'):
    v = b['pure']-b[k]
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
