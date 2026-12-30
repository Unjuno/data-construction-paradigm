import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R56.run import np,policies,table,mismatch,scores


def duplicate(c,shared):
    t = np.zeros((2,2))
    for truth in range(2):
        for a in range(2):
            for b in range(2):
                w = (c if a else 1-c)*((a==b) if shared else (c if b else 1-c))
                for i in range(2):
                    for j in range(2):
                        t[truth^a^i,truth^b^j] += .5*w*(.05 if i else .95)*(.05 if j else .95)
    return t


def lock(paths,short):
    for d in range(257):
        est = (1-np.sqrt(max(0,1-2*d/256)))/2
        risks = scores(short,paths,est)
        yield est,min(risks,key=lambda k:risks[k][0])


def trial():
    paths = policies()
    start = perf_counter()
    locked = list(lock(paths,dict(table(4,128,8))))
    search = perf_counter()-start
    tab = dict(table(32,8192,8))
    for c in (0,.1,.2,.3,.4,.5):
        e = .05+.9*c
        actual = scores(tab,paths,e)
        best = min(v[0] for v in actual.values())
        risk = np.array([mismatch(tab,paths[k],e,est) for est,k in locked])
        oracle = np.array([actual[k][0] for _,k in locked])
        assert np.all(risk>=oracle-1e-12)
        for shared in (True,False):
            pair = duplicate(c,shared)
            assert abs(pair.sum()-1)<1e-12
            if shared:
                np.testing.assert_allclose(pair,duplicate(0,True),atol=1e-14,rtol=0)
            q = pair[0,1]+pair[1,0]
            rate = .05 if shared else e
            assert abs(q-2*rate*(1-rate))<1e-12
            weights = binom.pmf(np.arange(257),256,q)
            assert abs(weights.sum()-1)<1e-12
            yield c,e,'shared' if shared else 'separate',q,weights@risk,weights@oracle,best,actual['fixed0'][0],search


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('c e design disagreement risk oracle best no_probe search_s'.split())
        out.writerows(trial())
