import csv
import sys
from pathlib import Path
from time import perf_counter
from itertools import combinations,permutations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R257.run import setup,np,graph


def design(graphs):
    pairs = list(combinations(range(6),2))
    edges = np.array([[pairs.index(e) for e in g] for g in graphs])
    return edges,np.array(pairs).T,np.array(list(permutations(range(3))))


def trial():
    x,p,graphs = setup()
    edges,(i,j),codes = design(graphs)
    for seed in range(25800,25928):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(6)
        true = graphs.index(graph(np.argsort(perm)))
        y = x[:,perm]
        enc = codes[rng.integers(6,size=6)]
        z = enc[np.arange(6),y]
        start = perf_counter()
        compare = codes[:,z[:,i]]==z[:,j]
        oracle = y[:,i]==y[:,j]
        assert np.all((compare==oracle).all(1).sum(0)==1)
        setup_s = perf_counter()-start
        obs = np.zeros(len(x),int)
        prev = 0
        locked = []
        for n in (32,128,512):
            start = perf_counter()
            obs += rng.multinomial(n-prev,p.mean(0))
            prev = n
            idx = (compare.transpose(0,2,1)@obs).argmax(0)
            aligned = compare[idx,:,np.arange(len(i))].T
            for arm,equal in enumerate((compare[0],aligned,oracle)):
                best = (equal.T@obs)[edges].sum(1).argmax()
                exact = best==true and np.array_equal(equal[:,edges[true]],oracle[:,edges[true]])
                count = (~equal[:,edges[best]]).sum(1)
                locked.append((n,arm,best,int(exact),count,perf_counter()-start))
        a,b = [rng.multinomial(8192,q) for q in p]
        for n,arm,best,exact,count,cost in locked:
            rule = np.bincount(count,weights=b-a,minlength=5)>0
            fraction = rule[count]@(p[1]-p[0])/(507/32768)
            yield [seed,n,arm,true,best,exact,fraction,setup_s,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n arm truth best exact fraction setup_s cumulative_s'.split())
        out.writerows(trial())
