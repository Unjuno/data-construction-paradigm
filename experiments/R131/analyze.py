import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(4,2,18)
assert (a['L']==np.array([4,8,16,32])[:,None,None]).all()
assert (a['rho']==np.array([.3,.6])[None,:,None]).all()
for k in ('ambiguity','local','global_hit','tv','triple_local','triple_global'):
    print(k,a[k].mean(2))
print(a['cumulative_s'][:,-1,-1].sum())
