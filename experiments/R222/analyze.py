from run import np,sys
from scipy.stats import spearmanr
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8')
assert (a['idx']==np.arange(128)).all()
i,j = np.triu_indices(len(a),1)
for target in ('low','high'):
    y = a[target]
    print(target,y.argmax(),y.max(),y.mean())
    for n in ('2','3','8'):
        x = a['tv'+n]
        best = x.argmax()
        assert (a['best'+n]==best).all()
        u,v = x[i]-x[j],y[i]-y[j]
        inv = (u*v<0)&(abs(u)>1e-12)&(abs(v)>1e-12)
        print(n,best,spearmanr(x,y).statistic,y[best],y.max()-y[best],inv.mean())
print(a['source_s'][0],a['target_s'][0])
