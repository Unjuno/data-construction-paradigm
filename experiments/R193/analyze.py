from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,2)
assert (a['seed']==np.arange(19300,19332)[:,None,None]).all()
assert (a['spacing']==np.array(SPACINGS)[:,None]).all()
assert (a['n']==[1,4]).all()
for k in ('original','pre','energy','cross'):
    print(k,a[k].mean(0))
gain = a['original']-a['pre']
for d in ((a['energy'][:,:,0]-a['energy'][:,:,1]).mean(1),*gain.mean(1).T,*gain[:,:,1].T):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0].sum(0),a['cumulative_s'][:,-1,-1].sum(),a['ref_s'].max())
