import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(256,2,2)
assert (a['pool']==[0,1]).all()
assert (a['narrow'][:,:,0]==[256,2048]).all()
assert (a['seed']==np.arange(412000,412256)[:,None,None]).all()
for k in ('miss','false','mae'):
    print(k,a[k].mean(0))
for v in (a['mae'][:,:,1]-a['mae'][:,:,0]).T:
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
