import csv
import sys
from pathlib import Path
from itertools import combinations
from math import exp,log1p
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R400.run import np,scan,policy,TRUE,BLOCK,DEN

LENGTHS = (8,16,32,64)


def endpoint(k,L):
    return .25+.75*exp((1<<L)*log1p(-k/(1<<(L+1))))


def check():
    for k in (1,2,4):
        for L in (8,16):
            rate = k/(1<<(L+1))
            mat = np.eye(4)*(1-rate)+rate/4
            if L==8:
                p = np.eye(4)
                for _ in range(1<<L):
                    p = p@mat
            else:
                p = np.linalg.matrix_power(mat,1<<L)
            assert abs(p[0,0]-endpoint(k,L))<1e-10


def narrow():
    layouts = list(combinations(range(16),4))
    joint = np.array([[s in z and (s+1)%16 in z for z in layouts] for s in range(16)],int)
    # Both active sites have to be detected. All other outcomes give zero reward.
    prob = np.r_[np.full(16,225/4096),1-225/256]
    table = np.vstack((joint,np.zeros((1,len(layouts)),int)))
    assert np.allclose(prob@table,joint.sum(0)*225/4096)
    return prob,table


def errors(code,w,n,values,fp):
    results = np.zeros((2,2))
    for m in code:
        ix = [i for i in range(7) if m>>i&1]
        wide = w[ix].sum(0)
        negative = n[ix].sum(0)
        mass = BLOCK[m].sum()/36864
        success = BLOCK[m]@values/(16*DEN)
        for i,score in enumerate((wide,wide-negative)):
            best = score==score.max()
            results[i] += [mass-success[best].mean(),mass*fp[best].mean()]
    return results


def trial():
    check()
    prob,hits,_,values = scan(0)
    pn,hn = narrow()
    for seed in range(409000,409256):
        start = perf_counter()
        code = policy(np.random.default_rng(seed))
        rng = np.random.default_rng([409,seed,1])
        counts = rng.multinomial(512,prob.ravel()).reshape(prob.shape)
        pair = np.stack([rng.multinomial(n,pn) for n in counts.sum(1)])
        assert np.array_equal(pair.sum(1),counts.sum(1))
        w,n = counts@hits,pair@hn
        result = errors(code,w,n,values,pn@hn)
        null = errors(code,w,np.zeros_like(n),values,np.zeros(hits.shape[1]))
        assert np.array_equal(null[0],null[1]) and null[0,0]==result[0,0]
        elapsed = perf_counter()-start
        for L in LENGTHS:
            for k,arms in [(1,null),(2,result)]:
                gap = endpoint(k,L)-endpoint(4,L)
                for i,(miss,false) in enumerate(arms):
                    yield [seed,L,k,i,miss,false,gap,gap*(miss+false)/2,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L narrow arm miss false gap mae seconds'.split())
        out.writerows(trial())
