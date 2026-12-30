from run import np,sys,SPACINGS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(4,3)
assert (a['spacing']==SPACINGS).all()
assert (a['L']==np.array([12,12,32,32])[:,None]).all()
assert (a['shifted']==np.array([0,1,0,1])[:,None]).all()
for k,m,s in [('mean','sim_mean','se_mean'),('variance','sim_var','se_var')]:
    z = abs(a[k]-a[m])/a[s]
    print(k,z.max())
    assert z.max()<=6
print(a['chosen'],a['gap'][:,1],a['elapsed_s'].max())
