import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==66
for name in ('paired','shuffle','population','relation'):
    b = a[a['arm']==name]
    if len(b)>1:
        assert list(b['seed'])==list(range(13300,13332))
    v = b['tv']
    print(name,v.mean(),b['mse'].mean(),b['exact'].sum(),b['top'].mean(),b['next'].mean())
    if np.ptp(v)>0:
        print(t.interval(.95,31,loc=v.mean(),scale=v.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].sum()/2,a['fit_s'].sum(),a['audit_s'].sum())
