import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert list(a['rho'])==[0,.1,.25,.5,1]
assert (a['frozen']+1e-12>=a['supplied']).all()
for r in a:
    print(r['rho'],*(round(r[k]*1e6,6) for k in ['frozen','supplied','high_contribution','uncalibrated']))
print(a[-1])
