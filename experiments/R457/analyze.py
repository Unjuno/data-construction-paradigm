import sys
import numpy as np
from scipy.stats import sem,t
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1).reshape(2,16,256,20)
assert (a[...,0]==np.array([45702,45703])[:,None,None]).all()
assert (a[...,1]==np.arange(16)[:,None]).all()
assert (a[...,2]==np.arange(256)).all()
assert (a[...,3:6]==a[0,0,0,3:6]).all()
print(a[...,3:].mean((1,2)))
v = (a[0,...,16]-a[0,...,17]).ravel()
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
