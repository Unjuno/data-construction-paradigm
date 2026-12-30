from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,2)
assert (a['seed']==np.arange(22900,22964)[:,None,None]).all()
assert (a['rho']==np.array(TEST)[:,None]).all()
assert (a['mixed']==[0,1]).all()
for k in ('accuracy','shuffled','exact'):
    print(k,a[k].mean(0))
for d in (a['accuracy'][:,:,1]-a['accuracy'][:,:,0]).T:
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['gen_s'][:,0,0].sum(),a['fit_s'][:,0].sum(0),a['infer_s'][:,0,0].sum(),a['audit_s'][:,-1,-1].sum())
