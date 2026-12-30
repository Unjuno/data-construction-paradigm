from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,3,32)
for axis,(key,values) in enumerate(zip(('seed','spacing','rule','batch'),
        (range(18800,18832),SPACINGS,range(3),range(32)))):
    assert (np.moveaxis(a[key],axis,-1)==np.array(values)).all()
fixed = np.stack([a[k] for k in ('one','three','five')],axis=-1)
hits = a['chosen'][...,None]==SPACINGS
np.testing.assert_allclose((fixed*hits).sum(-1),a['mse'])
print(hits.sum((0,3))[:,0])
m = a['mse'].mean(3)
f = fixed[:,:,0].mean(2)
print(m.mean(0),f.mean(0))
for other in (f[:,:,2],m[:,:,1],m[:,:,2],f.diagonal(axis1=1,axis2=2),f.mean(2)):
    d = (other-m[:,:,0]).mean(1)
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0,0,0].sum(),a['cumulative_s'][:,-1,-1,-1].sum(),a['ref_s'].max())
