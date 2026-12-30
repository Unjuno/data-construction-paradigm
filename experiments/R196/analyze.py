from run import np,sys,RHOS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert (a['rho']==RHOS).all()
assert a['err'].max()<1e-10
for k in ('c0','end','minimum','roots','q1','err','elapsed_s'):
    print(k,a[k])
