import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert list(a['ratio'])==[1,2,3,4,6,8]
for k in ('familiar','frozen','supplied'):
    d = (a[k]-a['zero'])*1e6
    print(k,d.mean(),d)
print(a['selection_s'][0],a['setup_s'][0],a['eval_s'].sum())
