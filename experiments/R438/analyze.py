import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,3,256)
assert (a['n']==np.array([16,64,256])[:,None]).all()
assert (a['path']==np.arange(256)).all()
assert (a['batch']==np.arange(16)[:,None,None]).all()
floor = abs(a['y0']-a['y1'])/2
row = sum(abs(a['row'+i]-a['y'+i]) for i in '01')/2
pool = sum(abs(a['pooled']-a['y'+i]) for i in '01')/2
assert (pool>=floor-1e-14).all()
for x in (floor,row,pool):
    print(x.mean((0,2)))
for x in (floor,floor-row):
    v = x[:,2].ravel()
    print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.9875,len(v)-1))
