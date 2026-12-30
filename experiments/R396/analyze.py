import sys
import numpy as np
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1,usecols=(2,3)).reshape(256,5,2)
print(a.mean(0),a.mean((0,1)))
v = (a[:,:,0]-a[:,:,1]).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
