import csv
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R255.run import np,read


def graph(order):
    return tuple(sorted(tuple(sorted((order[i],order[i+1]))) for i in (0,1,3,4)))


def trial():
    graphs = sorted(set(map(graph,permutations(range(6)))))
    assert len(graphs)==90
    rows = read()
    x = np.array([list(z) for z,_,_ in rows])
    p = np.array([[float(a),float(b)] for _,a,b in rows]).T
    for seed in range(25600,25664):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(6)
        y = x[:,perm]
        true = graphs.index(graph(np.argsort(perm)))
        random = rng.integers(90)
        start = perf_counter()
        a,b = [rng.multinomial(32768,q,size=2) for q in p]
        train,val = b-a
        gen = perf_counter()-start
        start = perf_counter()
        edges = np.array(graphs)
        count = (y[:,edges[:,:,0]]!=y[:,edges[:,:,1]]).sum(2).T
        rules = np.stack([np.bincount(c,weights=train,minlength=5)>0 for c in count])
        pos = rules[np.arange(90)[:,None],count]
        scores = pos@val
        best = scores.argmax()
        cost = perf_counter()-start
        full = np.bincount(count[true],weights=train+val,minlength=5)>0
        assert np.array_equal(count[true],sum((x[:,i]!=x[:,i+1]).astype(int) for i in (0,1,3,4)))
        result = np.stack([pos[best],pos[true],pos[random],full[count[true]]])@(p[1]-p[0])
        yield [seed,true,best,random,scores[best]/32768,*result,gen,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed truth best draw validation selected known random full gen_s search_s'.split())
        out.writerows(trial())
