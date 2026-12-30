import sys
import numpy as np
from scipy.stats import t,sem

a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(16,504)
def risk(k):
    return np.where(a[k]==1,a['right'],a['left'])

print('duplicate',risk('duplicate').mean())
for k in ('fine','single'):
    gain = risk(k)-risk('duplicate')
    v = gain.mean(1)
    print(k,risk(k).mean(),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,15)*sem(v))
    changed = a[k]!=a['duplicate']
    assert (gain[~changed]==0).all()
    for correct in (True,False):
        mask = changed & ((a['duplicate']==a['sign'])==correct)
        print('corrected' if correct else 'lost',mask.sum(),gain[mask].mean(),gain[mask].sum()/gain.size,
              'better/tied/worse',(gain[mask]>0).sum(),(gain[mask]==0).sum(),(gain[mask]<0).sum())
print(a['reads'].mean(),[float(a[k][:,0].sum()) for k in a.dtype.names[-4:]])
