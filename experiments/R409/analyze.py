import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(256,4,2,2)
assert (a['L']==np.array([8,16,32,64])[None,:,None,None]).all()
assert (a['mae'][:,:,0,0]==a['mae'][:,:,0,1]).all()
for k in ('miss','false','gap','mae'):
    print(k,a[k][:,:,1,:].mean(0))
v = a['mae'][:,2,1,0]-a['mae'][:,2,1,1]
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
print('singleton',a['mae'][:,2,0,0].mean(),'seconds',a['seconds'][:,0,0,0].sum())
