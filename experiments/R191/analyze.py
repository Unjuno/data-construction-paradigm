from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(19100,19132)[:,None]).all()
assert (a['spacing']==SPACINGS).all()
for k in a.dtype.names[2:6]:
    print(k,a[k].mean(0),a[k].mean())
for u,v in [("random","true"),("duplicate","true"),("four","true")]:
    d = (a[u]-a[v]).mean(1)
    print(u,v,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(),a['cumulative_s'][:,-1].sum(),a['ref_s'].max())
