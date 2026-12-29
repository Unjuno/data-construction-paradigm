import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==136
for L in (4,8,16,32):
    b = a[(a['L']==L)&(a['model']=='known')]
    assert len(b)==18
    print(L,b['ambiguity'].mean(),b['frozen'].mean(),b['persistent'].mean()-b['iid'].mean(),b['reference_s'][0])
for arm in ('parity','learn'):
    b = a[a['model']==arm]
    assert list(b['seed'])==list(range(11400,11432))
    print(arm,b['iid_mse'].mean(),b['persistent_mse'].mean())
print(a['training_s'][0],a['readout_s'].sum())
