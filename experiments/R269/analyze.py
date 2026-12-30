import numpy as np
import sys
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1)
print(a)
print(a[:,1:4]/a[0,1])
