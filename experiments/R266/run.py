import csv
import sys
from pathlib import Path
from itertools import product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R252.run import A,B

DEN = 512*4096


def dual():
    x = np.array(list(product(range(4),repeat=6)))
    i = np.array([0,1,3,4])
    same = x[:,i]==x[:,i+1]
    mass = np.zeros((2,len(x)),dtype=np.int64)
    for mask in product(range(2),repeat=4):
        k = sum(mask)
        allowed = same[:,np.array(mask,bool)].all(1)
        assert allowed.sum()==4**(6-k)
        for arm,law in enumerate((A,B)):
            weight = 512*sum(w*q**k*(1-q)**(4-k) for q,w in law)
            assert weight.denominator==1
            mass[arm,allowed] += int(weight)*4**k
    assert (mass.sum(1)==DEN).all()
    return (x[:,:,None]>>np.arange(2))%2,mass


def trial():
    bits,mass = dual()
    root = Path(__file__).resolve().parents[1]
    with open(root/'R262/upgrades.csv') as f:
        fixed = {}
        for r in csv.DictReader(f):
            if int(r['universal']):
                fixed.setdefault(r['sensor'],r['upgrade'])
    with open(root/'R261/ambiguity.csv') as f:
        ref = {r['sensor']:float(r['tv']) for r in csv.DictReader(f)}

    def project(mask):
        index = bits[:,mask]@(2**np.arange(mask.sum()))
        z = np.zeros((2,2**mask.sum()),dtype=np.int64)
        for k in range(2):
            np.add.at(z[k],index,mass[k])
        assert (z.sum(1)==DEN).all()
        return z

    def tv(z):
        return abs(z[0]-z[1]).sum()/(2*DEN)

    for s in product(range(2),repeat=6):
        name = 's'+''.join(map(str,s))
        mask = np.array(s)[:,None]==np.arange(2)
        u = np.array(list(fixed[name][1:]),int).astype(bool)
        a,b = project(mask)
        single = tv((a,b))
        assert single==ref[name]
        two = abs(np.outer(a,a)-np.outer(b,b)).sum()/(2*DEN**2)
        upgraded = tv(project(mask|u[:,None]))
        assert single<=upgraded<=tv(mass) and single<=two
        yield [name,single,two,upgraded,6+u.sum(),tv(mass)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor single two upgraded cost dual'.split())
        out.writerows(trial())
