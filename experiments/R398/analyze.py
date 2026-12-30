import numpy as np
import sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,32,4)
assert (a['h']==[2,6,10,14]).all()
assert (a['choice']==np.stack([a[k] for k in a.dtype.names[13:19]],axis=-1).argmax(-1)).all()
for k in a.dtype.names[5:13]:
    print(k,a[k].mean(),a[k].mean((0,1)))
v = (a['constant']-a['learned']).mean((1,2))
print(v,v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
print('choice counts',np.bincount(a['choice'].astype(int).ravel(),minlength=6),a['baseline'][:,0,0])
print([float(a[k][:,0,0].sum()) for k in a.dtype.names[-4:]])
