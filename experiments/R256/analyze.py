import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64)
for k in ('validation','selected','known','random','full'):
    d = a[k]/(507/32768)
    print(k,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(sum(a['truth']==a['best']),(a['validation']-a['selected']).mean(),a['gen_s'].sum(),a['search_s'].sum())
