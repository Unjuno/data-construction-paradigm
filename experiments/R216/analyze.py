from run import np,sys,TEST
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,2,2)
for i,(k,v) in enumerate(zip(('rho','seed','discovery','diverse'),(TEST,range(21600,21632),[0,1],[0,1]))):
    assert (np.moveaxis(a[k],i,-1)==np.array(v)).all()
assert (a['code']==a['code'][0,:,:,:1]).all()
x = a['accuracy']
print(x.mean(1))
z = x[::2].mean(0)
diff = z[:,1]-z[:,0]
for d in (diff[:,1],diff[:,0],diff[:,1]-diff[:,0],z[:,1,1]-z[:,0,0]):
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
for k in ('fid','ctrl'):
    print(k,[np.bincount(v,minlength=6) for v in a[k][0,:,:,0].T])
print(a['candidates'][0,:,:,0].sum(0),a['discovery_s'][0,:,:,0].sum(0),a['gen_s'][0,:,0,0].sum(),a['fit_s'][0].sum(),a['test_s'][:,:,0,0].sum(),a['infer_s'].sum())
