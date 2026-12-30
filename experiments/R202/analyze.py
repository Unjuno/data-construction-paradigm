from run import np,sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,19)
assert (a['law'][:,-1]==-1).all()
assert (a['law'][:,:-1]==np.tile([0,1],9)).all()
for k in ('ordered','sorted','permuted','independent'):
    print(k,a[k].max(),a[k][:,-1],.5+.5*a[k][:,-1])
print(a['elapsed_s'].max())
