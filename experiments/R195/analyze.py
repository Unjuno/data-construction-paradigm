from run import np,sys,RHOS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(5,5,36)
assert (a['rho']==np.array(RHOS)[:,None,None]).all()
assert (a['spacing']==np.arange(1,6)[:,None]).all()
assert (a['state']==np.arange(36)).all()
ref = np.genfromtxt('../R194/limit.csv',delimiter=',',names=True).reshape(3,2,36)
for k in ('original','averaged'):
    np.testing.assert_allclose(a[k][1::2,::2].transpose(1,0,2),ref[k],atol=1e-12,rtol=0)
d = a['original']-a['averaged']
assert (a['law']==(a['state']//2)%2).all()
local,global_ = [d[a['law']==k].reshape(5,5,18) for k in (0,1)]
assert np.max(np.ptp(global_,axis=1))<1e-12
print(d.mean(2),local.mean(2),global_[:,0].mean(1))
print(a['enumerated'].sum(),a['elapsed_s'].max())
