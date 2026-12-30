import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R222.run import np,laws,draw,counts,score,evaluate

ARMS = [(3,64),(3,128),(8,64),(8,128)]


def trial():
    p = laws(12,.6)
    locked = []
    for seed in range(22400,22464):
        codes = draw(np.random.default_rng(seed),128)
        for i in range(4):
            j = (seed+i)%4
            n,width = ARMS[j]
            start = perf_counter()
            maps = np.eye(4)[codes[:width]]
            c,m = counts(n)
            vals = np.array([score(p@M,c,m) for M in maps])
            idx = vals.argmax()
            cost = perf_counter()-start
            locked.append([seed,j,n,width,len(c),idx,vals[idx],cost,maps[idx]])
    start = perf_counter()
    y = [(1+evaluate([r[-1] for r in locked],32,r,32))/2 for r in (.35,.85)]
    audit = perf_counter()-start
    for row,low,high in zip(locked,*y):
        yield [*row[:-1],low,high,audit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm n width states idx tv cost low high audit_s'.split())
        out.writerows(trial())
