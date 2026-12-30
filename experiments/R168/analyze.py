from run import np,sys,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,4)
assert (a['seed']==np.arange(16500,16532)[:,None,None]).all()
assert (a['mixed']==[ [0],[1] ]).all()
assert (a['n']==SIZES).all()
for k in ('peer','midpoint','own','informed','mae'):
    print(k,a[k].mean(0))
for d in (a['midpoint']-a['peer'])[:,:,2].T:
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0,0].sum(),a['elapsed_s'][:,0,0].sum(),a['cumulative_s'][:,:,-1].sum(),a['ref_s'].max())
