import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R277.run import F,tables,fixed


def utility(r):
    data = tables(r)
    act = {n+m:sum(rows,[]) for (n,m),rows in data.items()}
    result = {}
    for m in (2,3):
        for i,row in enumerate(data[3,m]):
            result[i,m] = [b*y-a*x for a,b in row for x,y in act[8-m]]
            assert sum(result[i,m])==0
    for m in (2,3):
        assert sum(max(v,0) for (i,j),vs in result.items() if j==m for v in vs)==fixed((5,6),act)
    return result,max(fixed(s,act) for s in ((5,6),(5,5),(4,6)))


def trial():
    source,_ = utility(F(1,4))
    with open(Path(__file__).resolve().parents[1]/'R278/sweep.csv') as f:
        target = F(next(r['value'] for r in csv.DictReader(f) if r['rate']=='1/4' and r['budget']=='11'))
    def best(d,i):
        return max((2,3),key=lambda m:sum(max(v,0) for v in d[i,m]))
    route = [best(source,i) for i in range(4)]
    for n in (5,3,4,6,7):
        r = F(n,20)
        d,base = utility(r)
        for i,m in enumerate(route):
            frozen = sum(v for v,s in zip(d[i,m],source[i,m]) if s>0)
            u,v = [sum(max(x,0) for x in d[i,j]) for j in (2,3)]
            yield [r,i,m,u,v,frozen,max(u,v),base,target]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate pattern route short long frozen optimum fixed source_ref'.split())
        out.writerows(trial())
