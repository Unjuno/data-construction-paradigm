from run import np,sys,values
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64,5)
x = a['mae']
bound = abs(values()[0]-values()[3])/4
print(values(),bound,x.mean(0),a['gen_s'].sum(),a['infer_s'].sum())
for d in (x[:,0]-x[:,2],x[:,0]-bound):
    print(d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
