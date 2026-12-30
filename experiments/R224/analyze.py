from run import np,sys,ARMS
from scipy.stats import t
a = np.sort(np.genfromtxt(sys.argv[1],delimiter=',',names=True),order=['seed','arm']).reshape(64,4)
assert (a['seed']==np.arange(22400,22464)[:,None]).all()
assert (np.stack([a['n'],a['width']],-1)==ARMS).all()
assert (a['tv'][:,1::2]>=a['tv'][:,::2]).all()
assert (a['idx']<a['width']).all()
y = (a['low']+a['high'])/2
for i,j in [(2,1),(3,2),(1,0)]:
    d = y[:,i]-y[:,j]
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
cost = a['cost'].sum(0)
print(y.mean(0),cost,cost[2]/cost[1],a['states'][0],a['audit_s'].max())
