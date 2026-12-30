import sys
import numpy as np
from scipy.stats import sem,t
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,256)
assert (a['batch']==np.arange(16)[:,None]).all()
assert (a['path']==np.arange(256)).all()
gap = abs(a['joint0']-a['joint1']).max()
assert gap<1e-11
c,d = [a['joint'+k]-a['marginal'+k] for k in '01']
v = (d-c).ravel()
print(gap,a['joint0'].mean(),c.mean(),d.mean())
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,len(v)-1))
