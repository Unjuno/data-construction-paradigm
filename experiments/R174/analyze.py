from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(17400,17432)[:,None]).all()
assert (a['order']==[0,1,2]).all()
assert (a['n']==64).all()
assert np.max(np.ptp(a['midpoint'],axis=1))<1e-12
from scipy.stats import binomtest
for k in ('tail','reject','guarded','adaptive','pooled'):
    print(k,a[k].mean(0))
print('old', (a['signal']>a['bound']).mean(0))
for x in a['reject'].T:
    print(binomtest(int(x.sum()),32).proportion_ci())
idx = np.random.default_rng(174).integers(32,size=(20000,32))
diff = a['adaptive']-a['guarded']
for d in (diff[:,2],-diff[:,0]):
    print(d.mean(),np.quantile(d[idx].mean(1),[.0125,.9875]))
print(a['setup_s'][:,0].sum(),a['elapsed_s'][:,0].sum(),a['cumulative_s'].sum(),a['ref_s'].max())
