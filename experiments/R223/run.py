import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R222.run import np,laws,draw,counts,score,evaluate

SIZES = (2,3,8)


def trial():
    codes = np.stack([draw(np.random.default_rng(s),128) for s in range(22300,22364)])
    maps = np.eye(4)[codes]
    source = laws(12,.6)
    locked = []
    for n in SIZES:
        start = perf_counter()
        c,m = counts(n)
        tv = np.array([[score(source@M,c,m) for M in menu] for menu in maps])
        locked.append((n,tv.argmax(1),tv.max(1),perf_counter()-start))
    start = perf_counter()
    for n,ids,best,cost in locked:
        winners = maps[np.arange(len(ids)),ids]
        for rho in (.35,.85):
            y = (1+evaluate(winners,32,rho,32))/2
            for i,j in enumerate(ids):
                yield [22300+i,n,j,'m'+''.join(map(str,codes[i,j])),best[i],rho,y[i],cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n idx code tv rho accuracy search_s elapsed_s'.split())
        out.writerows(trial())
