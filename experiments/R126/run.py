import csv
import sys
from pathlib import Path
from time import perf_counter
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R125.run import np,short,grid,choose,labels
from R122.run import states

SIZES = tuple(range(12,41,4))


def choices():
    src = states(8)[1][:,:2]
    assert np.max(abs(src-labels(8)))<1e-10
    for L in SIZES:
        probs,y = short(L)
        for n,step in [(64,1),(256,8)]:
            clock = perf_counter()
            counts = np.arange(0,n+1,step)
            scores = grid(probs,np.column_stack([y,src]),n,counts)
            norm = choose((scores[:,:2]/y.var(0)).sum(1))
            proxy = choose(scores[:,2:].mean(1))
            yield L,n,counts,norm,proxy,perf_counter()-clock


def trial():
    locked = list(choices())
    old = np.genfromtxt(root/'R124/frontier.csv',delimiter=',',names=True)
    ref = np.genfromtxt(root/'R125/normalized.csv',delimiter=',',names=True)
    for L,n,counts,norm,proxy,search in locked:
        clock = perf_counter()
        if n==64:
            y = labels(L)
        t = grid(short(L)[0],y,n,counts).mean(1)
        b = old[old['budget']==n]
        if L==32:
            np.testing.assert_allclose(t,b['target'],atol=1e-11,rtol=0)
        if L==24:
            r = ref[ref['n']==n]
            np.testing.assert_allclose(t,r['target'],atol=1e-11,rtol=0)
            assert r['selected'][norm]==1
        src = b['selected'].argmax()
        j = choose(t)
        yield [L,n,counts[norm],counts[proxy],counts[src],counts[j],t[norm],t[proxy],t[src],
               t[len(t)//2],t[j],search,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L n norm_k proxy_k src_k oracle_k norm proxy source half oracle search_s audit_s'.split())
        out.writerows(trial())
