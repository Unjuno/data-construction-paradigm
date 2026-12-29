import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert len(a)==6
for b in (16,32):
    rows = a[a['blocks']==b]
    print(b,rows['gap'],rows['disjoint'][0])
print(a[-1])
