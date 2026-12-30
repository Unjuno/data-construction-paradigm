from run import np,sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert (a['menu'][:64]==np.arange(22500,22564)).all()
assert (a['exact'][64:]==1).all()
print(a['exact'].sum()-2,a[0],a['elapsed_s'].max())
for k in ('error','entropy'):
    x = a[k][:64]
    print(k,x.min(),x.mean(),x.max())
