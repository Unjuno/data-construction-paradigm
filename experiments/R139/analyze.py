import sys
import numpy as np
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,3)
assert (a['seed']==np.arange(13700,13732)[:,None]).all()
assert (a['arm']==['joint','time','random']).all()
for k in a.dtype.names[2:-1]:
    print(k,a[k].mean(0))
d = a['gain'][:,0]
print(t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['seconds'].sum())
