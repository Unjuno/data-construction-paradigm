import csv
import sys
from pathlib import Path
from itertools import product
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R276.run import RATES,policy,fixed
from R252.run import A,B


def path(q,r,n):
    p = defaultdict(F)
    for i,j,k in product(range(4),repeat=3):
        u = (1+q*(4*(i==j)-1))*(1+q*(4*(j==k)-1))
        v = 1+q*q*(4*(i==k)-1)
        key = (i==k,) if n==2 else (i==k,int(i==j)+int(j==k))
        p[key] += ((1-r)*u+r*v)/64
    assert sum(p.values())==1
    return list(p.values())


def tables(r):
    paths = {(q,n):path(q,r,n) for q,_ in A+B for n in (2,3)}
    out = {}
    for n,m in product((2,3),repeat=2):
        rows = []
        for i in range(len(paths[F(0),n])):
            row = []
            for j in range(len(paths[F(0),m])):
                row.append(tuple(sum(w*paths[q,n][i]*paths[q,m][j] for q,w in law)
                                 for law in (A,B)))
            a,b = map(sum,zip(*row))
            assert a==b
            rows.append(row)
        assert sum(x for row in rows for x,_ in row)==1
        out[n,m] = rows
    return out


def best(options):
    return max(options,key=lambda t:(t[0],-t[1],-t[2]))


def sequential(data):
    @lru_cache(None)
    def solve(left,a=F(1),b=F(1)):
        options = [(abs(a-b)/2,F(0),0)]
        for n in (2,3):
            if left<n+2:
                continue
            value,cost = 0,n*(a+b)/2
            for i in range(len(data[n,2])):
                branches = []
                for m in (2,3):
                    if left<n+m:
                        continue
                    rows = data[n,m][i]
                    children = [solve(left-n-m,a*x,b*y) for x,y in rows]
                    mass = sum(a*x+b*y for x,y in rows)/2
                    branches.append((sum(v for v,_,_ in children),
                                     m*mass+sum(c for _,c,_ in children),m))
                v,c,_ = best(branches)
                value += v
                cost += c
            options.append((value,cost,n))
        return best(options)
    return solve


def trial():
    with open(Path(__file__).resolve().parents[1]/'R276/causal.csv') as f:
        old = {F(row['rate']):row for row in csv.DictReader(f)}
    for r in RATES:
        d = tables(r)
        actions = {n+m:sum(rows,[]) for (n,m),rows in d.items()}
        scores = [fixed(s,actions) for s in ((4,4,4),(6,6),(4,6),(5,5),(5,6))]
        assert scores[:3]==[F(old[r][k]) for k in ('endpoints','full','mixed')]
        group = policy(actions)(12)[0]
        v,c,n = sequential(d)(12)
        assert v>=group>=max(scores) and c<=12
        yield [r,n,c,v,group,max(scores),old[r]['causal'],old[r]['buffered']]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate first cost value group fixed old buffered'.split())
        out.writerows(trial())
