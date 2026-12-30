import csv
import sys
from run import F,A,B,P,moment

with open(sys.argv[1]) as f:
    data = [(r['path'],F(r['A']),F(r['B'])) for r in csv.DictReader(f)]
base = sum(p*p for p in P)
for n in range(1,6):
    rows = [r for r in data if len(r[0])==n]
    assert len(set(r[0] for r in rows))==len(rows)==3**n
    for i,law in enumerate((A,B),1):
        assert sum(r[i] for r in rows)==1
        assert sum(r[i] for r in rows if r[0][0]==r[0][-1])==base+(1-base)*moment(law,n-1)
    tv = sum(abs(a-b) for x,a,b in rows)/2
    print(n,tv,moment(B,n-1)-moment(A,n-1))
    assert (tv==0)==(n<=4)
# At D=2^32, each non-unit term q^D is bounded by (3/4)^128.
eps = F(3,4)**128
center = (1-base)*F(1,8)
radius = (1-base)*eps
assert 2**32>=128 and center-radius>F(7,100)
print('gap center, radius, risk center',center,float(radius),center/2)
