import csv
import sys
from pathlib import Path
from itertools import product,permutations,combinations
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R252.run import A,B
from R256.run import graph


def distributions(g,bits,eq):
    # Units 1/32768 = 1/(512 mask denominator x 64 observation denominator).
    out = np.zeros((2,64,64),dtype=np.int64)
    for mask in product(range(2),repeat=4):
        labels = np.arange(6)
        for flag,(i,j) in zip(mask,g):
            if flag:
                labels[labels==labels[i]] = labels[j]
        allowed = np.ones((64,64),bool)
        for i,j in combinations(range(6),2):
            if labels[i]==labels[j]:
                allowed &= (bits[:,i]!=bits[:,j])[:,None] | eq[i,j]
        n = allowed.sum(1)
        assert np.all(64%n==0)
        k = sum(mask)
        for arm,law in enumerate((A,B)):
            weight = 512*sum(w*q**k*(1-q)**(4-k) for q,w in law)
            assert weight.denominator==1
            out[arm] += int(weight)*(64//n[:,None])*allowed
    assert np.all(out.sum(2)==32768)
    return out


def trial():
    bits = np.array(list(product(range(2),repeat=6)))
    eq = {(i,j):bits[:,i]==bits[:,j] for i,j in combinations(range(6),2)}
    pair = np.stack(list(eq.values())).T.astype(int)
    true = graph(range(6))
    a,b = distributions(true,bits,eq)
    ref = a+b
    for (i,j),v in eq.items():
        moment = 0 if i//3!=j//3 else (8 if j-i==1 else 5)
        expected = 32768+2048*moment*(bits[:,i]==bits[:,j])
        for mass in (2*a,2*b):
            np.testing.assert_array_equal(mass@v,expected)
    full = np.zeros(64,int)
    pairs = np.zeros(64,int)
    for g in sorted(set(map(graph,permutations(range(6))))):
        mass = distributions(g,bits,eq).sum(0)
        full += (mass==ref).all(1)
        pairs += (mass@pair==ref@pair).all(1)
    assert np.all((pairs>=full)&(full>=1))
    for s,u,v,d in zip(bits,full,pairs,abs(a-b).sum(1)):
        yield ['s'+''.join(map(str,s)),u,v,d/65536]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor full pairs tv'.split())
        out.writerows(trial())
