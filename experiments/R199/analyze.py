from run import np,sys,Path
from itertools import permutations
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(2,2,2,2,36)
for i,k in enumerate(('obs','meta','orientation','target')):
    assert (np.moveaxis(a[k],i,-1)==[16,48]).all()
assert (a['state']==np.arange(36)).all()
ref = np.genfromtxt(Path(__file__).resolve().parents[1]/'R198/factorial.csv',delimiter=',',names=True).reshape(2,2,2,36)
for k in ('original','averaged'):
    for i in range(2):
        np.testing.assert_allclose(a[k][:,i,i],ref[k][:,i],atol=1e-10,rtol=0)
    print(k,a[k].mean(-1))
delta = (a['original']-a['averaged']).mean(-1)
effects = np.zeros(4)
for order in permutations(range(4)):
    key = [0]*4
    for j in order:
        before = delta[tuple(key)]
        key[j] = 1
        effects[j] += (delta[tuple(key)]-before)/24
np.testing.assert_allclose(effects.sum(),delta.flat[-1]-delta.flat[0])
print(effects,abs(effects[1])-abs(effects[2]),a['setup_s'].max(),a['elapsed_s'].max())
