import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(256,7,2)
assert (a['pool']==[0,1]).all()
assert (a['mae'][:,0,0]==a['mae'][:,0,1]).all()
for k in ('miss','false','mae'):
    print(k,a[k].mean(0).T)
for i in (2,4):
    v = a['mae'][:,i,0]-a['mae'][:,2,1]
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
