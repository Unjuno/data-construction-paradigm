from run import np,sys,ORDERS
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,6)
assert (a['seed']==np.arange(17700,17732)[:,None]).all()
assert (a['flip']==ORDERS).all()
assert (a['n']==64).all()
assert np.max(np.ptp(a['midpoint'],axis=1))<1e-12
assert (a['screened']==np.where(a['score']>.0005,a['pooled'],a['adaptive'])).all()
for k in ('score','reject','screened','old','adaptive','pooled'):
    print(k,a[k].mean(0))
for x in a['reject'].T:
    print(binomtest(int(x.sum()),32).proportion_ci())
idx = np.random.default_rng(177).integers(32,size=(20000,32))
for d in ((a['old']-a['screened'])[:,3],(a['screened']-a['adaptive'])[:,0]):
    print(d.mean(),np.quantile(d[idx].mean(1),[.0125,.9875]))
print(a['setup_s'][:,0].sum(),a['cumulative_s'][:,-1].sum(),a['ref_s'].max())
