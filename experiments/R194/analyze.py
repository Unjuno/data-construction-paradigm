from run import np,sys,SPACINGS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(3,2,36)
assert (a['spacing']==np.array(SPACINGS)[:,None,None]).all()
assert (a['rho']==np.array([.45,.75])[:,None]).all()
assert (a['state']==np.arange(36)).all()
for k in a.dtype.names[3:8]:
    print(k,a[k].mean((1,2)))
print((a['original']-a['averaged']).mean((1,2)))
print(a['setup_s'].max(),a['cumulative_s'].max())
