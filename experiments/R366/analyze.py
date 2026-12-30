import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,5,504)
assert (a['arm']==np.arange(5)[None,:,None]).all()
for k in ('risk','adjacent','hits','multi'):
    print(k,a[k][:,0].mean(),a[k][:,1:].mean())
v = (a['risk'][:,1:].mean(1)-a['risk'][:,0]).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
print([float(a[k][:,0,0].sum()) for k in ('trades','generation','training')],a['common'][:,:,0].sum(),a['search'][:,:,0].sum())
