from run import np,sys,SIZES
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(5,2,2)
assert (a['views']==np.array(SIZES)[:,None,None]).all()
assert (a['rho']==np.array([.35,.85])[:,None]).all()
assert (a['idx']==[489,172]).all()
assert (np.diff(a['tv'],axis=0)>=-1e-10).all()
print(a['accuracy'],a['accuracy'][:,:,0]-a['accuracy'][:,:,1],a['elapsed_s'].max())
