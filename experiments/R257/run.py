import sys
import csv
from itertools import combinations,permutations
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R256.run import np,read,graph


def setup():
    rows = read()
    x = np.array([list(z) for z,_,_ in rows],int)
    p = np.array([[float(a),float(b)] for _,a,b in rows]).T
    for i,j in combinations(range(6),2):
        moment = 0 if i//3!=j//3 else (.5 if j-i==1 else 5/16)
        np.testing.assert_allclose(p@(x[:,i]==x[:,j]),3/8+5/8*moment)
    graphs = sorted(set(map(graph,permutations(range(6)))))
    return x,p,graphs


def trial():
    x,p,graphs = setup()
    edges = np.array(graphs)
    for seed in range(25700,25828):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(6)
        y = x[:,perm]
        true = graphs.index(graph(np.argsort(perm)))
        random = rng.integers(90)
        start = perf_counter()
        count = (y[:,edges[:,:,0]]!=y[:,edges[:,:,1]]).sum(2).T
        build = perf_counter()-start
        obs = np.zeros(len(x),int)
        locked = []
        prev = 0
        for n in (32,128,512):
            start = perf_counter()
            obs += rng.multinomial(n-prev,p.mean(0))
            prev = n
            best = (count@obs).argmin()
            locked.append((n,best,perf_counter()-start))
        start = perf_counter()
        a,b = [rng.multinomial(8192,q) for q in p]
        rules = np.stack([np.bincount(c,weights=b-a,minlength=5)>0 for c in count])
        fit = perf_counter()-start
        scores = rules[np.arange(90)[:,None],count]@(p[1]-p[0])/(507/32768)
        for n,best,cost in locked:
            yield [seed,n,true,best,random,scores[best],scores[true],scores[random],build,cost,fit]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n truth best draw selected known random build_s step_s fit_s'.split())
        out.writerows(trial())
