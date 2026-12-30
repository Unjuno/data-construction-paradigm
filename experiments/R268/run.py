import csv
import sys
from pathlib import Path
from time import perf_counter
from itertools import permutations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R267.run import population,np
from R258.run import design,graph
from R266.run import dual


def setup():
    graphs = sorted(set(map(graph,permutations(range(6)))))
    edges,pairs,_ = design(graphs)
    codes = np.array(list(permutations(range(4))))
    bits,_ = dual()
    x = bits@np.array([2,1])
    (p,count),_ = population()
    return graphs,edges,pairs,codes,x,p,count


def calibrate(z,pairs,edges,codes):
    i,j = pairs
    hist = np.stack([np.bincount(4*z[:,a]+z[:,b],minlength=16) for a,b in zip(i,j)])
    scores = hist[:,4*np.arange(4)+codes].sum(2)
    maps = codes[scores.argmax(1)]
    best = scores.max(1)[edges].sum(1).argmax()
    return best,maps


def trial():
    graphs,edges,pairs,codes,x,p,count = setup()
    delta = p[1]-p[0]
    for seed in range(28200,28328):
        rng = np.random.default_rng(seed)
        start = perf_counter()
        a,b = [rng.multinomial(8192,q) for q in p]
        rule = np.bincount(count,weights=b-a)>0
        train = perf_counter()-start
        perm = rng.permutation(6)
        true = graphs.index(graph(np.argsort(perm)))
        y = x[:,perm]
        z = codes[rng.integers(24,size=6)][np.arange(6),y]
        obs = z[rng.choice(len(x),512,p=p.mean(0))]
        for n in (32,128,512):
            start = perf_counter()
            best,maps = calibrate(obs[:n],pairs,edges,codes)
            cost = perf_counter()-start
            start = perf_counter()
            e = edges[best]
            i,j = pairs[:,e]
            diff = maps[e,z[:,i]]!=z[:,j]
            exact = best==true and np.array_equal(diff,y[:,i]!=y[:,j])
            aligned = rule[diff.sum(1)]@delta
            raw = rule[(z[:,i]!=z[:,j]).sum(1)]@delta
            oracle = rule[count]@delta
            if exact:
                assert aligned==oracle
            yield [seed,n,true,best,int(exact),aligned,raw,oracle,train,cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n truth best exact aligned raw oracle train_s cal_s audit_s'.split())
        out.writerows(trial())
