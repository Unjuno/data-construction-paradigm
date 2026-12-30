from run import np,sys,ARMS,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,32,2,5)
for i,(k,v) in enumerate(zip(('rho','seed','n','arm'),([.45,.75],range(20600,20632),SIZES,ARMS))):
    assert (np.moveaxis(a[k],i,-1)==np.array(v)).all()
assert (a['code'][0]==a['code'][1]).all()
for k in ('empirical','true_tv','accuracy','realized'):
    print(k,a[k].mean((0,1)))
for d in (a['accuracy'][:,:,:,1]-a['accuracy'][:,:,:,0]).mean(0).T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
for k in ('candidates','gen_s','greedy_s','random_s'):
    print(k,a[k][0,:,:,0].sum(0))
print(a['setup_s'].max(),a['eval_s'].sum())
