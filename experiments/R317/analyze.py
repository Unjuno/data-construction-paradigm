from run import np,sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,9)
for k in a.dtype.names[3:8]:
    print(k,a[k][:,:,:6].mean((0,2)),a[k][:,:,6:].mean((0,2)))
d = (a['base']-a['adapted'])[:,2,:6].mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['search_s'][:,0,0].sum(),a['cal_s'][:,0,0].sum())
