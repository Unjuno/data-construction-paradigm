from run import *
assert len(set(SLOTS[REP,1]))==3
for v in range(6):
    for j in range(6):
        np.testing.assert_array_equal(PERM[j,PERM[v]],PERM[compose(v,j)])
laws = population(32)
np.testing.assert_allclose(laws,laws[:,PERM[-1]],atol=1e-14,rtol=0)
