from run import np,sys
from scipy.stats import binomtest,t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(96,2)
assert (a['seed']==np.arange(21100,21196)[:,None]).all()
assert (a['control']==[0,1]).all()
for k in ('pairs','rff'):
    for j,truth in enumerate((5,0)):
        v = a[k][:,j].astype(int)
        print(k,j,np.bincount(v,minlength=6),binomtest(int((v==truth).sum()),96).proportion_ci())
    assert (a[k]==np.stack([a[k[0]+str(i)] for i in range(6)],-1).argmin(2)).all()
d = (a['rff'][:,0]==5).astype(int)-(a['pairs'][:,0]==5)
print(d.mean(),*t.interval(.95,95,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(96)))
print(a['gen_s'][:,0].sum(),a['pair_s'][:,0].sum(),a['cumulative_s'][:,1].sum())
