from run import np,sys,tensor,laws,RHOS,factor
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,512)
assert (a['idx']==np.arange(512)).all()
assert (a['code']==a['code'][0]).all()
assert (a['rho']==np.array(RHOS)[:,None]).all()
pair = a['pair']/factor(np.array(RHOS))[:,None]
assert np.ptp(pair,axis=0).max()<1e-12
x,y = [tensor(laws(12,r)) for r in RHOS[::2]]
print('relative residual',np.linalg.norm(y-x*(x*y).sum()/(x*x).sum())/np.linalg.norm(y))
l,h = a['triple'][::2]
margin = np.minimum(l[:,None]-l,h-h[:,None])
i,j = np.unravel_index(margin.argmax(),margin.shape)
print('reversals', (margin>1e-6).sum(),'of',512*511//2)
print(i,j,a['code'][0,[i,j]],a['triple'][:,[i,j]],a['elapsed_s'].max())
