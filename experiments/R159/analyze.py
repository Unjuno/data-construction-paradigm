from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(32,2,2,3)
assert (a['seed']==np.arange(15700,15732)[:,None,None,None]).all()
assert (a['obs']==np.array([.6,.9])[:,None,None]).all()
assert (a['target']==np.array([.6,.9])[:,None]).all()
assert (a['arm']==['single','equal','mixture']).all()
np.testing.assert_allclose(a['mse'],a['variance']+a['bias']**2)
for k in ('mse','bias','variance'):
    print(k,a[k].mean(0))
x,y,z,w = a['mse'][:,:,:,2].reshape(32,4).T
for d in (y-z,w-y-z+x):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['cumulative_s'][:,:,-1,-1].sum())
