from run import np,sys,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,6,4)
assert (a['seed']==np.arange(14700,14732)[:,None,None]).all()
assert (a['permutation']==np.arange(6)[None,:,None]).all()
assert (a['n']==SIZES).all()
for k in ('center','exact','restored','raw','informed','invariant'):
    print(k,a[k].mean((0,1)))
for d in (a['invariant']-a['restored']).mean(1).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['diagnostic_s'][:,0,0].sum(),a['audit_s'][:,0,0].sum())
