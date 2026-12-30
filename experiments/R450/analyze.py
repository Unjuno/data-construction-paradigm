import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(16,256)
assert (a['batch']==np.arange(16)[:,None]).all()
assert (a['path']==np.arange(256)).all()
assert np.allclose(a['even0'],a['even1'],rtol=0,atol=1e-13)
floor = abs(a['y0']-a['y1'])/2
v = (floor-a['mixed']).ravel()
print(floor.mean(),a['mixed'].mean(),v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
