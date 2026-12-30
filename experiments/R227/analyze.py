from run import np,sys,ROOT
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,2)
old = np.genfromtxt(ROOT/'R226/readout.csv',delimiter=',',names=True).reshape(2,64,3).transpose(1,2,0)
assert (a['seed']+100==old['seed']).all()
for k in ('rho','arm','idx'):
    assert (a[k]==old[k]).all()
for k in ('oracle','accuracy','regret'):
    print(k,a[k].mean(0))
for d in (a['regret'][:,0].mean(1),(a['accuracy']-old['accuracy'])[:,0].mean(1)):
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['setup_s'][:,:,0].sum(),a['audit_s'].sum())
