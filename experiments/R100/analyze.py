import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert list(a['n'])==[1,8,16,32,64,128]
for r in a:
    print(r['n'],r['accuracy'],(min(r['four'],r['eight'])-r['adaptive'])*1e6,
          (r['signal']-r['adaptive'])*1e6)
print(a[-2:])
