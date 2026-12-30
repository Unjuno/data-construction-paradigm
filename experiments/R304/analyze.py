from run import np,sys,csv
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    a = np.array([r[3:] for r in list(csv.reader(f))[1:]],float).reshape(128,2,8)
print(a[:,:,:7].mean(0),a[:,:,7].sum(0))
d = (a[:,0,2:5]-a[:,1,2:5]).mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,127)*sem(d))
