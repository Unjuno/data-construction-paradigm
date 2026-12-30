from run import np,sys,ORDERS,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,6,5)
assert (a['seed']==np.arange(17800,17832)[:,None,None]).all()
assert (a['flip']==np.array(ORDERS)[:,None]).all()
assert (a['n']==SIZES).all()
assert np.max(np.ptp(a['midpoint'],axis=(1,2)))<1e-12
assert (a['corrected']==np.where(a['fallback'],a['pooled'],a['adaptive'])).all()
for j in (0,3,4):
    for k in ('between','noise','reject','fallback','screened','corrected'):
        print(k,a[k][:,j].mean(0))
    d = (a['screened']-a['corrected'])[:,j,0]
    print(d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std()>0 else 'constant')
print(a['setup_s'][:,0,0].sum(),a['cumulative_s'][:,-1,-1].sum(),a['ref_s'].max())
