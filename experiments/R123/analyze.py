from run import *
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert len(a)==255
r, = a[a['chosen']==1]
print(r,MASKS[int(r['id'])-1].reshape(3,3))
print('best',a[choose(a['target'])])
print('single minus pair',a['single'].min()-r['target'],'uniform',a['target'].mean(),'duplicate',a['target'][equality()])
