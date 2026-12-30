import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(8,3,504)
assert (a['width']==np.array([2,4,10])[None,:,None]).all()
for k in ('seed','gap','shift','rep','sign'):
    assert (a[k]==a[k][:,:1]).all()
scores = np.stack([a[k][:,:,0] for k in a.dtype.names[7:13]],axis=-1)
m = a['mass'][:,:,0]
assert np.array_equal(m,np.array([.5,1,1.5,2,3,6])[scores.argmax(-1)])
print('choices',m,'distinct per fit',[len(set(row)) for row in m])
for k in ('unit','selected'):
    print(k,a[k].mean((0,2)),a[k].mean())
v = (a['unit']-a['selected']).mean((1,2))
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,7)*sem(v))
for k in ('fit','shared'):
    print(k,a[k][:,0,0].sum())
for k in ('selection','deployment'):
    print(k,a[k][:,:,0].sum(0))
