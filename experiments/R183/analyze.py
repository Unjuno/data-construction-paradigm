from run import np,sys,SIZES
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,2,2,3)
assert (a['seed']==np.arange(18300,18332)[:,None,None,None]).all()
assert (a['control']==np.arange(2)[:,None,None]).all()
assert (a['independent']==np.arange(2)[:,None]).all()
assert (a['n']==SIZES).all()
for k in ('acc1','acc3','acc5','overall','inverted'):
    print(k,a[k].mean(0))
d = a['acc3'][:,0,0,2]
print(d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std()>0 else 'constant')
print(a['gen_s'][:,:,0,0].sum(),a['cumulative_s'][:,:,-1,-1].sum())
