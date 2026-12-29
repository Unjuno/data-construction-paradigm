from pathlib import Path
from time import perf_counter
from scipy.stats import binom
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R82.run import np,select,Evaluator,reference,MIXED


def endpoint(data,B):
    p,t = data
    weights = binom.pmf(np.arange(2*B+1)[:,None],2*B,p)
    mu = weights@t.mean(0)/weights.sum(1)
    return (weights[:,None,:]*(mu[:,None,None]-t)**2).sum()/t.size


def execute(filename,L=22,first=8300):
    rows = select(first,(1,))
    start = perf_counter()
    source = Evaluator(8,64,reference(8))
    risk,opt = min(((source.assess(o)[0],o) for o in MIXED),key=lambda v:v[0])
    lock = perf_counter()
    data = reference(L)
    ev = Evaluator(L,L*L,data)
    zero = (0,0,0)
    base = ev.assess(zero)[0]
    np.testing.assert_allclose(base,endpoint(data,L*L),atol=1e-12,rtol=0)
    ready = perf_counter()
    with open(filename,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio arm early late threshold missing label_error score shared_s permute_s fit_s target transitions audit_s population_s setup_s'.split())
        for name,policy,score in [('zero',zero,''),('population',opt,risk)]:
            rows.append((-1,1,name,*policy,'','',score,0,0,0))
        for row in rows:
            clock = perf_counter()
            out.writerow([*row,*ev.assess(row[3:6]),perf_counter()-clock,lock-start,ready-lock])


if __name__=='__main__':
    execute(sys.argv[1])
