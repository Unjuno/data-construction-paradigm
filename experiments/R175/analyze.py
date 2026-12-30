from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,5)
assert (a['seed']==np.arange(17500,17532)[:,None]).all()
assert (a['flip']==[0,.1,.25,.4,.5]).all()
assert (a['n']==64).all()
assert np.max(np.ptp(a['midpoint'],axis=1))<1e-12
for k in ('purity','fraction','tail','reject','guarded','adaptive','pooled'):
    print(k,a[k].mean(0))
print('old',(a['signal']>a['bound']).mean(0))
for d in (a['guarded']-a['pooled']).T:
    if d.std(ddof=1)>0:
        print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
    else:
        print('constant',d.mean())
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
