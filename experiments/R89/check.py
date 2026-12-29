from itertools import product
from run import eligible,integrate,np,Path
old = np.genfromtxt(Path(__file__).parents[1]/'R88/resets.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for row in old[old['mechanism']=='paired']:
    assert abs(integrate(2,int(row['episodes']))[1]-row['variance'])<1e-12
for d in (1,2):
    hist = np.zeros(3)
    for p in .5+np.arange(-4,5)/64:
        q = 2*p*(1-p)
        for x in product(range(2),repeat=4*d):
            m = np.array(x).reshape(2,2,d).any(2).all(1).sum()
            hist[m] += q**sum(x)*(1-q)**(4*d-sum(x))/9
    np.testing.assert_allclose(hist,eligible(4,d),atol=1e-12,rtol=0)
