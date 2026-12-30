from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,2)
assert (a['seed']==np.arange(22900,22964)[:,None,None]).all()
assert (a['rho']==np.array(TEST)[:,None]).all()
assert (a['mixed']==[0,1]).all()
for k in ('finite','population','exact','finite_loss','pop_loss'):
    print(k,a[k].mean(0))
for d in (a['population']-a['finite'])[:,:,1].T:
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['replay_s'][:,0,0].sum(),a['fit_s'][:,0,0].sum(),a['audit_s'][:,:,0].sum())
