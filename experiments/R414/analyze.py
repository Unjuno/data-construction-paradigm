import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(6,128)
assert (a['pair']==np.arange(6,12)[:,None]).all()
assert (a['rep']==np.arange(128)).all()
assert len(np.unique(a['seed']))==768
mask = a['share'].astype(bool)
print(mask.sum(1))
for k in ('miss','fp','mae'):
    d = a[k+'0']-a[k+'1']
    print(k,[row[m].mean() if m.any() else None for row,m in zip(d,mask)])
v = (d*mask).mean(0)
print(v.mean(),v.mean()+np.array([-1,1])*sem(v)*t.ppf(.975,127))
