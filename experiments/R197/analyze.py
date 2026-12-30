from run import np,sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert (a['scale']==[16,24,32,48]).all()
assert a['err'].max()<1e-10
for k in ('c0','end','minimum','roots','first','spacing5','err','setup_s','target_s','eval_s'):
    print(k,a[k])
