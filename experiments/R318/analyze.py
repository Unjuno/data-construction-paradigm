from run import sys,np
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,3,3)
for k in a.dtype.names[3:9]:
    print(k,a[k].mean(0))
d = a['outer'][:,2,2]-a['outer'][:,0,2]
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print(a['search_s'][:,0,0].sum(),a['cal_s'][:,:,0].sum(0))
