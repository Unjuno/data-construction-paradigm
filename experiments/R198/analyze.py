from run import np,sys,Path
from itertools import permutations
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,2,2,36)
for i,k in enumerate(('obs','meta','target')):
    assert (np.moveaxis(a[k],i,-1)==[16,48]).all()
assert (a['state']==np.arange(36)).all()
delta = (a['original']-a['averaged']).mean(-1)
ref = np.genfromtxt(Path(__file__).resolve().parents[1]/'R197/horizon.csv',delimiter=',',names=True)
for i,L in enumerate((16,48)):
    row = ref[ref['scale']==L][0]
    est = np.polynomial.polynomial.polyval(.6**4,[row['c'+str(j)] for j in range(5)])
    np.testing.assert_allclose(delta[i,i,i],est,atol=1e-10,rtol=0)
effects = np.zeros(3)
for order in permutations(range(3)):
    key = [0,0,0]
    for j in order:
        before = delta[tuple(key)]
        key[j] = 1
        effects[j] += (delta[tuple(key)]-before)/6
np.testing.assert_allclose(effects.sum(),delta[1,1,1]-delta[0,0,0])
print(delta,effects,a['setup_s'].max(),a['elapsed_s'].max())
