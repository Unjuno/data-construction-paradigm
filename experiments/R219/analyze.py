from run import np,sys,Path,template,factor
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,101)
assert (a['scale']==np.array([12,32])[:,None]).all()
assert a['residual'].max()<1e-12
r = (np.sqrt(33)-1)/8
mix = np.average(factor(np.array([.3,.6,.9])),weights=[1365,1366,1365])/factor(.6)
old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R218/population.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
tv = old['tv'].reshape(3,32,2,2)[0,0,:,0]
np.testing.assert_allclose(tv[1]/tv[0],mix,atol=1e-12,rtol=0)
x,y = map(template,(12,32))
print(a['residual'].max(),r,mix,factor(.6)/factor(r),a['elapsed_s'].max())
print(np.linalg.norm(y-x*(x*y).sum()/(x*x).sum())/np.linalg.norm(y))
