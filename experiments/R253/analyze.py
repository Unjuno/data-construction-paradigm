import sys
import csv
from run import F,probability,A,B,product

with open(sys.argv[1]) as f:
    rows = {tuple(map(int,z)):list(map(F,v)) for z,*v in list(csv.reader(f))[1:]}
assert len(rows)==729
for j in range(6):
    assert sum(v[j] for v in rows.values())==1
    if j<4:
        for x in product(range(3),repeat=3):
            for k in (0,3):
                assert sum(v[j] for z,v in rows.items() if z[k:k+3]==x)==probability(x,(A,B)[j%2])
tv = [sum(abs(v[j]-v[j+1]) for v in rows.values())/2 for j in (0,2,4)]
tv.append(abs(sum(v[0]-v[1] for z,v in rows.items() if z[0]==z[2] and z[3]==z[5])))
for name,d in zip(('shared','independent','long','both_return'),tv):
    print(name,d,float((1+d)/2),float((1-d)*F(5,128)))
print('ratio',tv[0]/tv[2])
