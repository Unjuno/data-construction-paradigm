import sys
import numpy as np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64)
for k in ('source','known','wrong','hidden'):
    x = a[k].mean(0)
    print(k,a[k].mean(1),x.mean(),x.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(x))
print(np.unique(a['cut'][0],return_counts=True),a['train_s'][0].sum(),a['audit_s'].sum())
