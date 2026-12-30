import csv
import sys
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from math import prod
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,DEN


def evaluate(m,n):
    raw = [(int(a),int(b)) for a,b in m.reshape(2,-1).T]
    den = DEN*256
    assert list(map(sum,zip(*raw)))==[den,den]
    groups = defaultdict(lambda:[0,0])
    for a,b in raw:
        groups[F(b,a)][0] += a
        groups[F(b,a)][1] += b
    values = []
    for k in range(1,n+1):
        diff = sum(abs(prod(a)-prod(b)) for row in product(groups.values(),repeat=k)
                   for a,b in [zip(*row)])
        values.append(F(diff,2*den**k))
    assert values[0]==F(sum(abs(a-b) for a,b in raw),2*den)
    check = sum(abs(a*c-b*d) for a,b in raw for c,d in raw)
    assert values[1]==F(check,2*den**2)
    return values


def trial():
    _,mass = dual()
    for numerator in (2,3,4):
        m = mass.reshape((2,)+(4,)*6)
        for axis in (2,5):
            m = (16-4*numerator)*m+numerator*m.sum(axis=axis,keepdims=True)
        yield [F(numerator,4),*evaluate(m,2),*evaluate(m.sum(axis=(2,5)),3)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate full1 full2 ends1 ends2 ends3'.split())
        out.writerows(trial())
