from run import np,sys
from scipy.stats import t,sem
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(64)
for k in a.dtype.names[5:12]:
    print(k,a[k].mean())
for p,q in (('original','both'),('original','all'),('original','odd'),('fixed','both')):
    d = a[p]-a[q]
    print(p,q,d.mean(),d.mean()+np.array([-1,1])*t.ppf(.975,63)*sem(d))
print([a[k].sum() for k in a.dtype.names[-3:]])
