from run import np,sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(4,36)
assert (a['state']==np.arange(36)).all()
assert (a['rho']==np.array([0,.45,.75,1])[:,None]).all()
assert (a['schedule_tv']==1).all()
for k in ('tv','control','elapsed_s'):
    print(k,a[k].max())
for k in ('original','averaged','pooled'):
    assert np.isfinite(a[k][1:3]).all()
    print(k,a[k][1:3].max())
