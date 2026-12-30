from run import np,sys,ARMS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(64,4)
assert (a['seed']==np.arange(23100,23164)[:,None]).all()
assert (a['arm']==ARMS).all()
for k in ('low','mid','high'):
    print(k,a[k].mean(0))
for j in (0,2,3):
    d = a['high'][:,1]-a['high'][:,j]
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['gen_s'][:,0].sum(),a['base_s'][:,0].sum(),a['extra_s'].sum(0),a['audit_s'][:,0].sum())
