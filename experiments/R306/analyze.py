from run import np,sys,csv
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    x = np.array([r[3:] for r in list(csv.reader(f))[1:]],float).reshape(128,2,-1)
print(x.mean(0),x[:,0,-2:].sum(0))
v = x[:,:,4:7].mean(2)
d = v[:,0]-v[:,1]
print(v.mean(0),d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
