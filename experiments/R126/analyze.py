from run import np,sys,SIZES
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(-1,2)
assert (a['L']==np.array(SIZES)[:,None]).all() and (a['n']==[64,256]).all()
d = a['norm']-a['proxy']
print('gains',d,d.mean())
for k in ['norm','proxy','source','half']:
    print(k,(a[k]-a['oracle']).mean(0))
print(a['search_s'].sum(),a['audit_s'].sum())
