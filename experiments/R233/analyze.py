from run import np,sys
from scipy.stats import t
a = np.sort(np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8'),order=['seed','arm']).reshape(64,3)
assert (a['seed']==np.arange(23300,23364)[:,None]).all()
assert (a['arm']==np.arange(3)).all()
for k in ('tv','low','high'):
    print(k,a[k].mean(0))
y = (a['low']+a['high'])/2
for v in (y,a['low'],a['high']):
    d = v[:,1]-v[:,0]
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['attempts'].sum(0),a['gen_s'].sum(0),a['search_s'].sum(0),a['audit_s'].max())
