import numpy as np
import sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,504)
print(a['mass'][:,0])
for k in a.dtype.names[6:16]:
    print(k,a[k].mean())
for ref in ((a['duplicate']+a['fine'])/2,a['unit']):
    v = (ref-a['selected']).mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,7)*sem(v))
print([float(a[k][:,0].sum()) for k in a.dtype.names[-3:]])
