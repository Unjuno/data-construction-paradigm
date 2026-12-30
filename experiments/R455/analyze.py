import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,256,5)
assert (a['batch']==np.arange(16)[:,None,None]).all()
assert (a['path']==np.arange(256)[:,None]).all()
assert (a['arm']==np.arange(5)).all()
for k in a.dtype.names[3:]:
    print(k,a[k].mean((0,1)))
for k in ('zero','other'):
    v = (a[k][...,0]-a[k][...,1]).ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
