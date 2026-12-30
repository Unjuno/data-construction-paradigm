from run import np,sys
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,3,32,2,2)
for i,(k,v) in enumerate(zip(('scale','rho','seed','n','arm'),([12,32],[.45,.6,.75],range(21300,21332),[64,256],[0,2]))):
    assert (np.moveaxis(a[k],i,-1)==np.array(v)).all()
for k in ('accuracy','posterior','informed'):
    print(k,a[k].mean(2))
gap = a['posterior']-a['accuracy']
d = gap[1,2,:,1,0]-gap[1,1,:,1,0]
print(d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print(a['setup_s'].max(),a['gen_s'][...,0].sum(),a['infer_s'].sum(),a['audit_s'].sum())
