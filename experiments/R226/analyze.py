from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,64,3)
assert (a['seed']==np.arange(22600,22664)[:,None]).all()
assert (a['rho']==np.array(TEST)[:,None,None]).all()
assert (a['arm']==np.arange(3)).all()
assert (a['idx'][0]==a['idx'][1]).all()
for k in ('accuracy','shuffled'):
    print(k,a[k].mean(1),a[k].mean((0,1)))
    for i in (1,2):
        d = (a[k][:,:,0]-a[k][:,:,i]).mean(0)
        mask = a['idx'][0,:,0]==a['idx'][0,:,i]
        assert (d[mask]==0).all()
        print(mask.sum(),d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8))
print(a['search_s'][0].sum(0),a['gen_s'][0,:,0].sum(),a['fit_s'][0].sum(0),a['test_s'][:,:,0].sum(),a['infer_s'].sum())
