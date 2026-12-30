import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(256,7)
assert (a['narrow']==[0,32,64,128,256,384,448]).all()
for k in ('miss','false','mae','absent'):
    print(k,a[k].mean(0))
v = a['mae'][:,0]-a['mae'][:,4]
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
