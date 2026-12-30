from run import csv,np,sys
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    x = np.array([row[3:] for row in list(csv.reader(f))[1:]],float).reshape(128,5,3)
print(x.mean(0),x[:,:,2].sum(0))
d = x[:,1,1]-x[:,3,1]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
