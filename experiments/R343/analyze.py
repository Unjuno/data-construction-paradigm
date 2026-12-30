import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,504)
acc = {}
for k in ('fine','duplicate','left','right'):
    acc[k] = (np.where(a[k]>.5,1,-1)==a['sign']).astype(float)
    print(k,acc[k].mean(),'ties',(a[k]==.5).sum())
for x in (acc['fine'],(acc['left']+acc['right'])/2):
    gain = acc['duplicate']-x
    v = gain.mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,15)*sem(v))
    print([float(gain[a['gap']==g].mean()) for g in np.unique(a['gap'])])
print(a['fit'][:,0].sum(),a['infer'][:,0].sum())
