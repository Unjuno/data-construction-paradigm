from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,2,2)
for i,(k,v) in enumerate(zip(('rho','seed','human','diverse'),(TEST,range(21500,21532),[0,1],[0,1]))):
    assert (np.moveaxis(a[k],i,-1)==np.array(v)).all()
assert (a['code']==a['code'][0,:,:,:1]).all()
x = a['accuracy']
print(x.mean(1))
diff = x[:,:,:,1]-x[:,:,:,0]
for d in (diff[::2,:,0].mean(0),diff[1,:,0],diff[::2,:,1].mean(0)):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['discovery_s'][0,:,0,0].sum(),a['gen_s'][0,:,0,0].sum(),a['fit_s'][0].sum((0,1)),a['test_s'][:,:,0,0].sum(),a['infer_s'].sum())
