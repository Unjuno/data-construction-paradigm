import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(6,5)
assert (a['pairs']==[2,4,8,16,32]).all()
print('false common',a['false_common'][0])
print('regret',a['regret'].mean(0)*1e6)
for k in ['always_common_loss','always_familiar_loss']:
    print(k,a[k].mean()*5e5)
print(a['lock_s'][0,0],a['cumulative_s'][-1,-1])
