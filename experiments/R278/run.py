import csv
import sys
from pathlib import Path
from itertools import combinations_with_replacement
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R277.run import F,RATES,tables,sequential,policy,fixed


def trial():
    with open(Path(__file__).resolve().parents[1]/'R277/paths.csv') as f:
        old = {F(row['rate']):row for row in csv.DictReader(f)}
    for r in RATES:
        start = perf_counter()
        d = tables(r)
        actions = {n+m:sum(rows,[]) for (n,m),rows in d.items()}
        adaptive = sequential(d)
        whole = policy(actions)
        scores = {s:fixed(s,actions) for k in range(1,5)
                  for s in combinations_with_replacement((4,5,6),k) if sum(s)<=16}
        for budget in range(8,17):
            base,s = max((v,s) for s,v in scores.items() if sum(s)<=budget)
            v,c,n = adaptive(budget)
            g = whole(budget)[0]
            assert v>=g>=base and c<=budget
            if budget==12:
                assert (v,g,base,c)==tuple(F(old[r][k]) for k in ('value','group','fixed','cost'))
            yield [r,budget,n,c,v,g,base,''.join(map(str,s)),perf_counter()-start]
        adaptive.cache_clear()
        whole.cache_clear()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate budget first cost value group fixed schedule cumulative_s'.split())
        out.writerows(trial())
