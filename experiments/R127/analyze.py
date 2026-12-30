import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(8,2,2)
assert (a['name']==['frozen','affine']).all()
assert (a['L']==np.arange(12,41,4)[:,None,None]).all()
assert (a['n']==np.array([64,256])[None,:,None]).all()
for k in ('table','optimum','regret','bias','total'):
    print(k,a[k].mean((0,1)))
d = a['total'][:,:,0]-a['total'][:,:,1]
print(d,d.mean(),a['setup_s'].max(),a['search_s'].sum((0,1)),a['audit_s'].sum())
