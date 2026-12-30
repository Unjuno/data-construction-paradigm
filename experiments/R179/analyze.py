from run import np,sys,SPACINGS
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(32,3,2,2,2)
for axis,(key,values) in enumerate(zip(('seed','spacing','head','flip','calibration'),
        (range(17900,17932),SPACINGS,[0,1],[-1,.25],[0,1]))):
    assert (np.moveaxis(a[key],axis,-1)==np.array(values)).all()
m = a['mse']
assert np.max(np.ptp(m[:,2],axis=(1,3)))<1e-12
assert (a['reject'][:,:,0]==a['reject'][:,:,1]).all()
for j in range(2):
    print(m[:,:,:,j,:].mean(0),a['reject'][:,:,0,j,:].mean(0))
    d = m[:,0,0,j,0]-m[:,0,1,j,1]
    print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'][:,0,0,0,0].sum(),a['cumulative_s'][:,-1,-1,-1,-1].sum(),a['ref_s'].max())
