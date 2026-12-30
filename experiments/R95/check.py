from run import table,np
from math import comb
for law in ('mixture','beta'):
    tab = table(8,law)
    for h in range(9):
        np.testing.assert_allclose(sum(comb(h,u)*tab[h,u] for u in range(h+1)),1,rtol=0,atol=1e-12)
        np.testing.assert_allclose(tab[h,:h+1],tab[h,h::-1],rtol=0,atol=1e-12)
