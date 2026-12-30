from run import csv,sys,np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    a = np.array([r[-2:] for r in list(csv.reader(f))[1:]],float).reshape(128,3,33,2)
x = a[...,0]
print(x.mean((0,2)),np.quantile(x,.9,axis=2).mean(0),x.max(2).mean(0),a[:,:,0,1].sum(0))
d = (x[:,:2].mean(1)-x[:,2]).mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
