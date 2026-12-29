import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R54.run import np,history,table,evaluate

GRID = (0,.01,.05,.1,.2,.4,.5)


def policies():
    paths = {'fixed0':{(0,0,0):1}}
    paths.update({f'fixed{j}':history(j,9) for j in range(1,9)})
    paths.update({f'lead{j}':history(8,j) for j in (1,2,3)})
    return paths


def calibrate(rng,e):
    direction = rng.integers(2,size=256)
    a,b = direction ^ (rng.random((2,256))<e)
    d = int((a!=b).sum())
    return d,(1-np.sqrt(max(0,1-2*d/256)))/2


def scores(tab,paths,e):
    return {k:evaluate(tab,v,e) for k,v in paths.items()}


def run():
    start = perf_counter()
    paths = policies()
    short = dict(table(4,128,8))
    setup = perf_counter()-start
    locked = []
    for seed in range(5500,5532):
        rng = np.random.default_rng(seed)
        for e in GRID:
            start = perf_counter()
            d,estimate = calibrate(rng,e)
            results = scores(short,paths,estimate)
            winner = min(results,key=lambda k:results[k][0])
            locked.append((seed,e,d,estimate,winner,perf_counter()-start))
    long = dict(table(32,8192,8))
    audit = {}
    for e in GRID:
        actual = scores(long,paths,e)
        perfect = scores(short,paths,e)
        audit[e] = actual,min(perfect,key=lambda k:perfect[k][0]),min(actual,key=lambda k:actual[k][0])
    for seed,e,d,estimate,winner,cost in locked:
        actual,perfect,oracle = audit[e]
        yield [seed,e,d,estimate,winner,perfect,oracle,actual[winner][0],
               actual['lead2'][0],actual[perfect][0],actual[oracle][0],actual[winner][1],
               512,cost,setup]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed e d estimate choice perfect oracle risk lead2 perfect_risk oracle_risk probes calibration_reads search_s setup_s'.split())
        out.writerows(run())
