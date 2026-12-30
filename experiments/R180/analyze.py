from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,3,2)
for axis,(key,values) in enumerate(zip(('seed','spacing','candidate','flip'),
        (range(18000,18032),SPACINGS,SPACINGS,[-1,.25]))):
    assert (np.moveaxis(a[key],axis,-1)==np.array(values)).all()
m = a['mse'].mean(3)
selected = a['chosen'][:,:,:,0]==a['candidate'][:,:,:,0]
assert (selected.sum(2)==1).all()
r = (m*selected).sum(2)
print(selected.sum(0),m.mean(0),r.mean(0),r.mean())
for other in (m[:,:,2],m.mean(2),m.diagonal(axis1=1,axis2=2)):
    d = (other-r).mean(1)
    print(d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std()>0 else 'constant')
print(a['setup_s'][:,0,0,0].sum(),a['route_s'][:,:,0,0].sum(),a['cumulative_s'][:,-1,-1,-1].sum(),a['ref_s'].max())
