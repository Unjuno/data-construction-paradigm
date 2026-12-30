import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==12
for k in ('paired','shared','new_orientation'):
    print(k,a['gap'][a['mechanism']==k]*1e6)
print(a[-1])
