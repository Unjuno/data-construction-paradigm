import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(2,16,256)
assert (a['sparse']==np.arange(2)[:,None,None]).all()
assert (a['batch']==np.arange(16)[:,None]).all()
assert (a['path']==np.arange(256)).all()
for k in a.dtype.names[3:]:
    print(k,a[k].mean((1,2)))
d = a['ya']-a['yf']
for v in (d[0].ravel(),-d[1].ravel()):
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
