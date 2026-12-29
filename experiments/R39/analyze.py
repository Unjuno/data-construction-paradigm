import sys
import csv
from run import mass_for,np,targets

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['m']),r['pairing'],int(r['mask'])):r for r in rows}
assert len(a)==len(rows)
for (m,mode,mask),r in a.items():
    l = 21844-m
    perm = np.arange(16).reshape(4,4).T.ravel()
    np.testing.assert_allclose(mass_for(m,l),np.roll(mass_for(l,m)[perm],16,axis=1),atol=1e-12)
    transposed = int(((mask>>perm)&1)@(1<<np.arange(16)))
    other = a[l,mode,transposed]
    for k in ['mi',*targets()]:
        key = {'original':'opposite','opposite':'original'}.get(k,k)
        assert abs(float(r[k])-float(other[key]))<1e-10
    print(m,mode,mask,'gap',float(r['opposite'])-float(r['original']),'terminal',r['terminal'])
