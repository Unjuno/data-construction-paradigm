from run import np,sys,SIZES,MAPS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,32,4,4)
for axis,(key,vals) in enumerate(zip(('rho','seed','n','arm'),([.45,.75],range(20400,20432),SIZES,list(MAPS)))):
    assert (np.moveaxis(a[key],axis,-1)==np.array(vals)).all()
print(a['accuracy'].mean(1),a['realized'][:,:,-1].mean(1))
for d in a['accuracy'][:,:,-1,0]-a['accuracy'][:,:,-1,1]:
    print(d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0,0,0].sum(),a['gen_s'][:,:,:,0].sum(),*[a[k].sum((0,1,2)) for k in ('encode_s','likelihood_s')])
