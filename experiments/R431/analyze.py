import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(32,6,256)
assert (a['arm']==np.arange(6)[:,None]).all()
assert (a['batch']==np.arange(32)[:,None,None]).all()
assert (a['path']==np.arange(256)).all()
for k in ('clip','rate','mass','mae'):
    print(k,a[k].mean((0,2)))
v = (a['mae'][:,3]-a['mae'][:,2]).ravel()
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
