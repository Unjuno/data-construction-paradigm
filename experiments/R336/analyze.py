import numpy as np
from scipy.stats import t,sem
import sys

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(12,7,72,2)
assert (a['side']==[0,1]).all()
assert (a['pred'][...,0]==a['pred'][...,1]).all()
p = a['pred'][...,0]
sign = a['sign'][...,0]
effect = (a['learned'][...,0]-a['learned'][...,1])/2
gain = (effect*p).mean(2)
print('gain',gain.mean(0),'informed',(effect*sign).mean((0,2)))
print('accuracy',((1+p*sign)/2).mean(),'abstain',(p==0).mean())
print('fixed',a['learned'].mean(),'blind',a['learned'].mean()-gain.mean())
for v in (gain.mean(1),gain[:,-2:].mean(1)-gain[:,:2].mean(1)):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,11)*sem(v))
print(a['reads'].mean(),[float(a[k][:,0,0,0].sum()) for k in a.dtype.names[-4:]])
