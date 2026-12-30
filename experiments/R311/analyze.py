from run import np,sys,csv
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    a = np.array([r[3:] for r in list(csv.reader(f))[1:]],float).reshape(256,5,-1)
for s in (slice(0,1),slice(1,3),slice(3,6),slice(6,8)):
    print(a[:,:,s].mean((0,2)))
d = (a[:,0,3:6]-a[:,2,3:6]).mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(d),a[:,:,-1].sum(0))
