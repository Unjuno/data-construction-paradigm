from run import np,sys,SPACINGS
from scipy.stats import binomtest
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3)
assert (a['seed']==np.arange(18200,18232)[:,None]).all()
assert (a['spacing']==SPACINGS).all()
for k in ('diff','concat','baseline','mean'):
    print(k,(a[k][:,:,None]==SPACINGS).sum(0))
    print(binomtest(int((a[k][:,1]==3).sum()),32).proportion_ci())
d = (a['diff'][:,1]==3).astype(int)-(a['baseline'][:,1]==3)
idx = np.random.default_rng(182).integers(32,size=(20000,32))
print(d.mean(),np.quantile(d[idx].mean(1),[.025,.975]))
for k in ('train_mu','test_mu'):
    print(k,a[k].mean(0))
print(a['gen_s'][:,0].sum(),a['read_s'][:,0].sum())
