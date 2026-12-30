from run import np,sys
from scipy.stats import t,sem
a = np.loadtxt(sys.argv[1],delimiter=',',skiprows=1).reshape(64,3,-1)
x = a[:,:,3:12].reshape(64,3,3,3).mean(3)
print(x.mean(0),a[:,0,-1].sum())
d = (x[:,1,:2]-x[:,0,:2]).mean(1)
print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
