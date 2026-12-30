from run import np,sys,Path,DESIGNS
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(2,36,4)
assert (a['design']==list(DESIGNS)).all()
assert (a['state']==np.arange(36)[:,None]).all()
assert (a['law']==(a['state']//2)%2).all()
ref = np.genfromtxt(Path(__file__).resolve().parents[1]/'R194/limit.csv',delimiter=',',names=True).reshape(3,2,36)
for k in ('original','averaged','pooled'):
    np.testing.assert_allclose(a[k][:,:,3],ref[k][1],atol=1e-10,rtol=0)
    assert np.max(np.ptp(a[k][a['law']==1].reshape(-1,4),axis=1))<1e-10
    x = a[k].mean(1)
    print(k,x,x.mean(0),np.mean(x[:,0]-x[:,2]))
print(a['elapsed_s'].max())
